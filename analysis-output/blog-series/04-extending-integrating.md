# Extending and Integrating DeepSpeed

**Analysis Commit:** [`4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`](https://github.com/deepspeedai/DeepSpeed/tree/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e)

## What You'll Learn

- How to integrate DeepSpeed with HuggingFace Transformers and other frameworks
- Extension points for custom optimizers and schedulers
- Pipeline parallelism with PipelineModule
- Automatic tensor parallelism injection
- Writing custom CUDA operations
- Configuration extension patterns

## Introduction

DeepSpeed is designed to be extended and integrated. In this post, we explore the extension points that let you customize behavior and the integration patterns that make DeepSpeed work seamlessly with popular frameworks.

## HuggingFace Transformers Integration

DeepSpeed integrates deeply with HuggingFace:

```python
from transformers import Trainer, TrainingArguments

training_args = TrainingArguments(
    output_dir="./output",
    deepspeed="ds_config.json",  # Just add this
    per_device_train_batch_size=4,
    ...
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
)
trainer.train()
```

### How It Works

HuggingFace's `Trainer` calls DeepSpeed internally:

```python
# Inside Trainer
if self.args.deepspeed:
    from transformers.integrations import DeepSpeedPlugin

    self.model, self.optimizer, _, _ = deepspeed.initialize(
        model=self.model,
        optimizer=self.optimizer,
        config=self.args.deepspeed,
    )
```

### Configuration for HuggingFace

```json
{
    "train_batch_size": "auto",
    "train_micro_batch_size_per_gpu": "auto",
    "gradient_accumulation_steps": "auto",

    "zero_optimization": {
        "stage": 2,
        "overlap_comm": true
    },

    "fp16": {
        "enabled": "auto"
    },

    "optimizer": {
        "type": "AdamW",
        "params": {
            "lr": "auto",
            "betas": "auto",
            "eps": "auto"
        }
    }
}
```

The `"auto"` values are replaced by HuggingFace at runtime.

## Custom Optimizers

DeepSpeed supports custom optimizers via callables:

```python
def create_my_optimizer(model_parameters, config):
    """Custom optimizer factory"""
    return MyCustomOptimizer(
        model_parameters,
        lr=config.get('lr', 1e-4),
        momentum=config.get('momentum', 0.9)
    )

engine, optimizer, _, _ = deepspeed.initialize(
    model=model,
    optimizer=create_my_optimizer,  # Pass factory function
    config=config
)
```

### Registering Built-in Style

```python
# Register with DeepSpeed optimizer registry
from deepspeed.runtime.config import DeepSpeedOptimizer

@DeepSpeedOptimizer.register("MyOptimizer")
class MyOptimizer(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        defaults = dict(lr=lr)
        super().__init__(params, defaults)

    def step(self, closure=None):
        # Custom update logic
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                p.data.add_(p.grad, alpha=-group['lr'])
```

Then use in config:

```json
{
    "optimizer": {
        "type": "MyOptimizer",
        "params": {
            "lr": 1e-4
        }
    }
}
```

## Pipeline Parallelism

For very deep models, split layers across GPUs:

```python
from deepspeed.pipe import PipelineModule, LayerSpec

class MyPipelineModel(PipelineModule):
    def __init__(self, num_stages):
        specs = [
            # Stage 0
            LayerSpec(nn.Embedding, vocab_size, hidden_size),
            LayerSpec(TransformerBlock, hidden_size),
            LayerSpec(TransformerBlock, hidden_size),

            # Stage 1
            LayerSpec(TransformerBlock, hidden_size),
            LayerSpec(TransformerBlock, hidden_size),
            LayerSpec(nn.Linear, hidden_size, vocab_size),
        ]

        super().__init__(
            layers=specs,
            num_stages=num_stages,
            loss_fn=nn.CrossEntropyLoss()
        )
```

[Source: `deepspeed/pipe/__init__.py`](https://github.com/deepspeedai/DeepSpeed/blob/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e/deepspeed/runtime/pipe/module.py)

### Pipeline Configuration

```json
{
    "train_batch_size": 256,
    "train_micro_batch_size_per_gpu": 8,

    "pipeline": {
        "stages": 4,
        "activation_checkpoint_interval": 1
    },

    "zero_optimization": {
        "stage": 1
    }
}
```

### Pipeline Engine

```python
from deepspeed.pipe import PipelineEngine

engine = PipelineEngine(
    model=pipeline_model,
    optimizer=optimizer,
    config=config
)

# Training loop
for batch in dataloader:
    loss = engine.train_batch(batch)
```

## Automatic Tensor Parallelism

DeepSpeed can automatically inject tensor parallelism:

```python
import deepspeed

# Load model normally
model = AutoModelForCausalLM.from_pretrained("bigscience/bloom-7b1")

# Auto-inject TP
engine = deepspeed.init_inference(
    model,
    tensor_parallel={"tp_size": 4},  # Split across 4 GPUs
    dtype=torch.float16
)
```

[Source: `deepspeed/module_inject/auto_tp.py`](https://github.com/deepspeedai/DeepSpeed/blob/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e/deepspeed/module_inject/auto_tp.py)

### How Auto-TP Works

```python
class AutoTP:
    def __init__(self, model, tp_size):
        self.model = model
        self.tp_size = tp_size

    def inject(self):
        for name, module in self.model.named_modules():
            if self._is_attention(module):
                # Shard QKV projections column-wise
                self._shard_linear_col(module.q_proj)
                self._shard_linear_col(module.k_proj)
                self._shard_linear_col(module.v_proj)

                # Shard output projection row-wise
                self._shard_linear_row(module.o_proj)

            elif self._is_mlp(module):
                # Shard first linear col-wise, second row-wise
                self._shard_linear_col(module.gate_proj)
                self._shard_linear_row(module.down_proj)

    def _shard_linear_col(self, linear):
        # Column parallelism: partition output features
        weight = linear.weight.chunk(self.tp_size, dim=0)[self.rank]
        linear.weight = nn.Parameter(weight)
```

### Custom Model Support

Add tensor parallelism support for new models:

```python
class MyModelPolicy(TransformerPolicy):
    @staticmethod
    def match(module):
        return module.__class__.__name__ == "MyAttention"

    def attention(self):
        return (
            self.client_module.query,
            self.client_module.key,
            self.client_module.value
        )

    def mlp(self):
        return (
            self.client_module.fc1,
            self.client_module.fc2
        )

# Register policy
from deepspeed.module_inject import policy
policy.register_policy(MyModelPolicy)
```

## Writing Custom Operations

Add fused CUDA kernels:

### 1. Define Op Builder

```python
# my_op_builder.py
from deepspeed.ops.op_builder import OpBuilder

class MyFusedOpBuilder(OpBuilder):
    NAME = "my_fused_op"

    def sources(self):
        return ['csrc/my_op/my_kernel.cu']

    def include_paths(self):
        return ['csrc/my_op/includes']

    def nvcc_args(self):
        return [
            '-O3',
            '--use_fast_math',
            '-gencode', 'arch=compute_80,code=sm_80'
        ]
```

### 2. Implement CUDA Kernel

```cpp
// csrc/my_op/my_kernel.cu
#include <cuda_runtime.h>
#include <torch/extension.h>

__global__ void my_fused_kernel(
    float* output,
    const float* input,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // Fused operation
        output[idx] = input[idx] * 2.0f + 1.0f;
    }
}

torch::Tensor my_op_forward(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int size = input.numel();

    const int threads = 256;
    const int blocks = (size + threads - 1) / threads;

    my_fused_kernel<<<blocks, threads>>>(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        size
    );

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &my_op_forward, "My fused op forward");
}
```

### 3. Use in Python

```python
# Load op (JIT compiles on first use)
my_op = MyFusedOpBuilder().load()

# Use op
output = my_op.forward(input_tensor)
```

## Custom Learning Rate Schedulers

```python
from deepspeed.runtime.lr_schedules import LRSchedulerBase

class MyScheduler(LRSchedulerBase):
    def __init__(self, optimizer, total_steps, warmup_ratio=0.1):
        self.total_steps = total_steps
        self.warmup_steps = int(total_steps * warmup_ratio)
        super().__init__(optimizer)

    def get_lr(self):
        step = self.last_epoch
        if step < self.warmup_steps:
            # Linear warmup
            return [base_lr * step / self.warmup_steps
                    for base_lr in self.base_lrs]
        else:
            # Cosine decay
            progress = (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            return [base_lr * 0.5 * (1 + math.cos(math.pi * progress))
                    for base_lr in self.base_lrs]
```

Use with config:

```json
{
    "scheduler": {
        "type": "MyScheduler",
        "params": {
            "total_steps": 10000,
            "warmup_ratio": 0.1
        }
    }
}
```

## Configuration Extension

Add custom configuration sections:

```python
from deepspeed.runtime.config import DeepSpeedConfigModel

class MyFeatureConfig(DeepSpeedConfigModel):
    enabled: bool = False
    threshold: float = 0.5
    mode: str = "default"

# Access in your code
class MyExtension:
    def __init__(self, config):
        my_config = MyFeatureConfig(**config.get('my_feature', {}))
        if my_config.enabled:
            self.threshold = my_config.threshold
```

## Integration with PyTorch Lightning

```python
from pytorch_lightning import Trainer
from pytorch_lightning.strategies import DeepSpeedStrategy

trainer = Trainer(
    accelerator="gpu",
    devices=4,
    strategy=DeepSpeedStrategy(
        stage=2,
        offload_optimizer=True,
        cpu_checkpointing=True,
    ),
    precision=16,
)

trainer.fit(model, datamodule)
```

## Common Integration Patterns

### 1. Checkpoint Compatibility

```python
# Save DeepSpeed checkpoint
engine.save_checkpoint(save_dir)

# Convert to standard PyTorch format
from deepspeed.utils.zero_to_fp32 import convert_zero_checkpoint_to_fp32_state_dict

state_dict = convert_zero_checkpoint_to_fp32_state_dict(save_dir)
torch.save(state_dict, "model.pt")

# Load in vanilla PyTorch
model = MyModel()
model.load_state_dict(torch.load("model.pt"))
```

### 2. Inference After Training

```python
# Training
engine, _, _, _ = deepspeed.initialize(model=model, config=train_config)
# ... train ...
engine.save_checkpoint("checkpoint")

# Inference
model = MyModel()
model.load_state_dict(convert_zero_checkpoint_to_fp32_state_dict("checkpoint"))
model.eval()

# Or use DeepSpeed inference
inference_engine = deepspeed.init_inference(
    model,
    mp_size=1,
    dtype=torch.float16
)
```

### 3. Gradient Accumulation Awareness

```python
for step, batch in enumerate(dataloader):
    loss = engine(batch)
    engine.backward(loss)

    # Check if optimizer stepped
    if engine.is_gradient_accumulation_boundary():
        # Log, evaluate, etc.
        log_metrics(step, loss)

    engine.step()
```

## Key Takeaways

1. **HuggingFace integration is seamless** - Just add deepspeed config path
2. **Custom optimizers via callables** - Pass factory function to initialize
3. **Pipeline parallelism with LayerSpec** - Define model as layer specifications
4. **Auto-TP with policies** - Register policies for new architectures
5. **Custom ops with OpBuilder** - JIT-compiled CUDA kernels
6. **Standard checkpoints possible** - Convert ZeRO checkpoints to state_dict

## What's Next

We've seen how to extend and integrate DeepSpeed. In the next post, we'll analyze performance—understanding bottlenecks, using profiling tools, and optimizing throughput.

---

*This post is part of a 6-part series on DeepSpeed internals. Based on commit [`4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`](https://github.com/deepspeedai/DeepSpeed/tree/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e).*
