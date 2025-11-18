# Patterns and Practices in DeepSpeed

**Analysis Commit:** [`4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`](https://github.com/deepspeedai/DeepSpeed/tree/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e)

## What You'll Learn

- Design patterns that make DeepSpeed extensible and maintainable
- How policy-based module injection transforms models automatically
- The hardware abstraction layer that enables multi-platform support
- Hook-based gradient management patterns
- Error handling and resilience strategies
- Testing patterns for distributed systems

## Introduction

Building a distributed training system that works across NVIDIA, AMD, Intel, and CPU hardware while remaining extensible is challenging. DeepSpeed solves this through careful application of design patterns. In this post, we'll explore the patterns that make DeepSpeed work.

## Pattern 1: Composition Over Inheritance

Instead of requiring users to subclass base classes, DeepSpeed wraps existing PyTorch objects:

```python
# Not this (inheritance)
class MyModel(DeepSpeedModel):
    def forward(self, x):
        ...

# This (composition)
model = MyModel()  # Regular PyTorch
engine, _, _, _ = deepspeed.initialize(model=model, ...)
```

### Why This Works

```python
class DeepSpeedEngine(torch.nn.Module):
    def __init__(self, model, ...):
        super().__init__()
        self.module = model  # Wrap, don't inherit

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def __getattr__(self, name):
        # Delegate attribute access to wrapped module
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.module, name)
```

[Source: `deepspeed/runtime/engine.py:2166-2193`](https://github.com/deepspeedai/DeepSpeed/blob/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e/deepspeed/runtime/engine.py#L2166-L2193)

**Benefits:**
- Works with any PyTorch model
- Existing code requires minimal changes
- Model can be extracted for evaluation
- Third-party libraries remain compatible

## Pattern 2: Policy-Based Module Injection

DeepSpeed can automatically transform models for optimization without user code changes. This uses a policy pattern:

```python
# Policy defines what to replace
class HFBertLayerPolicy(TransformerPolicy):
    def attention(self):
        return self.client_module.attention.self.query, \
               self.client_module.attention.self.key, \
               self.client_module.attention.self.value

# Injection engine uses policy
class AutoTP:
    def inject(self, model, policy):
        for name, module in model.named_modules():
            if policy.match(module):
                replacement = self._create_optimized(module, policy)
                self._replace_module(model, name, replacement)
```

[Source: `deepspeed/module_inject/auto_tp.py`](https://github.com/deepspeedai/DeepSpeed/blob/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e/deepspeed/module_inject/auto_tp.py)

### Policy Interface

```python
class TransformerPolicy:
    """Base policy for transformer models"""

    def attention(self):
        """Return (query, key, value) linear layers"""
        raise NotImplementedError

    def mlp(self):
        """Return MLP layers"""
        raise NotImplementedError

    def layernorm(self):
        """Return layer normalization modules"""
        raise NotImplementedError

    @staticmethod
    def match(module) -> bool:
        """Check if module should be replaced"""
        raise NotImplementedError
```

[Source: `deepspeed/module_inject/policy.py`](https://github.com/deepspeedai/DeepSpeed/blob/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e/deepspeed/module_inject/policy.py)

**Benefits:**
- Separation of what to replace (policy) from how to replace (injector)
- Easy to add support for new model architectures
- Users get optimizations without code changes

## Pattern 3: Hardware Abstraction Layer

DeepSpeed runs on diverse hardware through abstraction:

```python
from deepspeed.accelerator import get_accelerator

# Same code, different hardware
accelerator = get_accelerator()
accelerator.device_count()           # Works on CUDA, ROCm, XPU, HPU
accelerator.synchronize()
accelerator.empty_cache()
```

### Accelerator Interface

```python
class DeepSpeedAccelerator:
    """Abstract interface for hardware accelerators"""

    def device_name(self, device_index): ...
    def device_count(self): ...
    def current_device(self): ...
    def set_device(self, device_index): ...
    def synchronize(self, device_index=None): ...
    def empty_cache(self): ...
    def memory_allocated(self): ...
    def max_memory_allocated(self): ...

# Concrete implementations
class CUDA_Accelerator(DeepSpeedAccelerator):
    def device_count(self):
        return torch.cuda.device_count()

class XPU_Accelerator(DeepSpeedAccelerator):
    def device_count(self):
        return torch.xpu.device_count()
```

[Source: `deepspeed/accelerator/real_accelerator.py`](https://github.com/deepspeedai/DeepSpeed/blob/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e/deepspeed/accelerator/real_accelerator.py)

**Benefits:**
- Single codebase for all platforms
- New accelerators added without changing core code
- Tests run on available hardware

## Pattern 4: Hook-Based Gradient Management

ZeRO uses PyTorch's hook system to intercept gradients for partitioned reduction:

```python
class DeepSpeedZeroOptimizer:
    def __init__(self, ...):
        # Register backward hooks on all parameters
        for param in self.module.parameters():
            if param.requires_grad:
                param.register_hook(self._make_grad_hook(param))

    def _make_grad_hook(self, param):
        def hook(grad):
            # Accumulate gradient for reduction
            self._add_to_bucket(param, grad)

            # Trigger reduction when bucket is full
            if self._bucket_full():
                self._reduce_bucket()

            # Return None to signal grad is handled
            return None

        return hook
```

[Source: `deepspeed/runtime/zero/stage_1_and_2.py:979-1100`](https://github.com/deepspeedai/DeepSpeed/blob/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e/deepspeed/runtime/zero/stage_1_and_2.py#L979-L1100)

### Bucket Fusion

Hooks enable efficient communication through bucketing:

```python
def _add_to_bucket(self, param, grad):
    # Find bucket for this gradient
    bucket = self._get_bucket(param)

    # Copy gradient to bucket
    bucket.add(grad)

    if bucket.is_full():
        # Fuse communication for all grads in bucket
        self._reduce_bucket_async(bucket)

def _reduce_bucket_async(self, bucket):
    # Single collective for entire bucket
    handle = dist.reduce_scatter(
        bucket.output,
        bucket.buffer,
        async_op=True
    )
    self._pending_handles.append(handle)
```

**Benefits:**
- Automatic gradient interception
- Communication overlaps with backward pass
- Bucketing reduces collective operation overhead

## Pattern 5: Configuration Validation with Pydantic

DeepSpeed uses Pydantic for configuration validation:

```python
from pydantic import BaseModel, validator

class ZeroConfig(BaseModel):
    stage: int = 0
    reduce_scatter: bool = True
    reduce_bucket_size: int = 500_000_000
    overlap_comm: bool = True

    @validator('stage')
    def validate_stage(cls, v):
        if v not in [0, 1, 2, 3]:
            raise ValueError(f"Invalid ZeRO stage: {v}")
        return v

    @validator('reduce_bucket_size')
    def validate_bucket_size(cls, v):
        if v <= 0:
            raise ValueError("reduce_bucket_size must be positive")
        return v
```

[Source: `deepspeed/runtime/zero/config.py`](https://github.com/deepspeedai/DeepSpeed/blob/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e/deepspeed/runtime/zero/config.py)

**Benefits:**
- Type checking at parse time
- Clear error messages for invalid config
- Default values documented in schema

## Pattern 6: Lazy Initialization

Operations are JIT-compiled on first use:

```python
class OpBuilder:
    def __init__(self):
        self._op = None

    def load(self):
        if self._op is None:
            # First use: compile CUDA kernel
            self._op = self._build()
        return self._op

    def _build(self):
        from torch.utils.cpp_extension import load
        return load(
            name=self.NAME,
            sources=self.sources(),
            extra_cflags=self.cxx_args(),
            extra_cuda_cflags=self.nvcc_args()
        )

# Usage
fused_adam = FusedAdamBuilder().load()
```

[Source: `deepspeed/op_builder/builder.py`](https://github.com/deepspeedai/DeepSpeed/blob/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e/op_builder/builder.py)

**Benefits:**
- Fast installation (no build during pip install)
- Only used ops are compiled
- Works without CUDA if not using GPU ops

## Pattern 7: Error Handling - Fail Fast

DeepSpeed validates early and fails with clear messages:

```python
class DeepSpeedEngine:
    def __init__(self, ...):
        # Validate early
        self._do_optimizer_sanity_check()
        self._validate_batch_size()
        self._check_zero_stage_requirements()

    def _validate_batch_size(self):
        """Fail fast on invalid batch size configuration"""
        if self.train_batch_size() % self.dp_world_size != 0:
            raise ValueError(
                f"train_batch_size ({self.train_batch_size()}) must be "
                f"divisible by dp_world_size ({self.dp_world_size})"
            )

        micro_batch = self.train_micro_batch_size_per_gpu()
        if micro_batch <= 0:
            raise ValueError(f"Invalid micro batch size: {micro_batch}")
```

[Source: `deepspeed/runtime/config.py:942-1001`](https://github.com/deepspeedai/DeepSpeed/blob/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e/deepspeed/runtime/config.py#L942-L1001)

### Overflow Detection

Runtime checks for numerical issues:

```python
class CheckOverflow:
    def __init__(self, param_groups):
        self.param_groups = param_groups

    def check(self):
        """Check for inf/nan in gradients across all ranks"""
        overflow = False

        for group in self.param_groups:
            for param in group['params']:
                if param.grad is not None:
                    if self._has_inf_or_nan(param.grad):
                        overflow = True
                        break

        # Synchronize across ranks
        overflow_tensor = torch.tensor([overflow], dtype=torch.float)
        dist.all_reduce(overflow_tensor)

        return overflow_tensor.item() > 0
```

[Source: `deepspeed/runtime/utils.py`](https://github.com/deepspeedai/DeepSpeed/blob/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e/deepspeed/runtime/utils.py)

## Testing Patterns

### Distributed Test Fixtures

```python
class DistributedTest:
    """Base class for distributed tests"""

    world_size = 2  # Override in subclass

    def __init__(self):
        # Set up distributed environment
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ['MASTER_PORT'] = str(find_free_port())

    def run(self, test_fn):
        # Spawn processes for each rank
        mp.spawn(
            self._worker,
            args=(test_fn,),
            nprocs=self.world_size
        )

    def _worker(self, rank, test_fn):
        # Initialize distributed
        dist.init_process_group(
            backend='nccl',
            rank=rank,
            world_size=self.world_size
        )
        # Run test
        test_fn(rank)
```

[Source: `tests/conftest.py`](https://github.com/deepspeedai/DeepSpeed/blob/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e/tests/conftest.py)

### Test Isolation

```python
@pytest.mark.parametrize("zero_stage", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
class TestZeroOptimizer(DistributedTest):
    world_size = 4

    def test_basic_training(self, zero_stage, dtype):
        config = {
            "zero_optimization": {"stage": zero_stage},
            "fp16": {"enabled": dtype == torch.float16}
        }
        # Test implementation
```

## Anti-Patterns to Avoid

### 1. Don't Check Rank in Core Logic

```python
# Bad: Scattered rank checks
def forward(self, x):
    if dist.get_rank() == 0:
        print(f"Input shape: {x.shape}")
    ...

# Good: Use rank-aware logging
from deepspeed.utils import log_dist
log_dist(f"Input shape: {x.shape}", ranks=[0])
```

### 2. Don't Hardcode Device Types

```python
# Bad: Assumes CUDA
tensor = tensor.cuda()

# Good: Use accelerator abstraction
from deepspeed.accelerator import get_accelerator
tensor = tensor.to(get_accelerator().current_device_name())
```

### 3. Don't Ignore Gradient Accumulation

```python
# Bad: Always step
for batch in dataloader:
    loss = model(batch)
    loss.backward()
    optimizer.step()  # Wrong at accumulation boundaries

# Good: Respect accumulation
for batch in dataloader:
    loss = engine(batch)
    engine.backward(loss)
    engine.step()  # Handles accumulation internally
```

## Key Takeaways

1. **Composition enables flexibility** - Wrap, don't require inheritance
2. **Policies separate concerns** - What vs. how for module injection
3. **Abstraction enables portability** - Single codebase, multiple platforms
4. **Hooks enable interception** - Gradients managed without modifying models
5. **Fail fast with clarity** - Validate early, message clearly
6. **Lazy loading improves UX** - Compile on use, not install

## What's Next

We've explored the patterns that make DeepSpeed maintainable. In the next post, we'll see how to extend DeepSpeed—adding custom optimizers, supporting new models, and integrating with external frameworks.

---

*This post is part of a 6-part series on DeepSpeed internals. Based on commit [`4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`](https://github.com/deepspeedai/DeepSpeed/tree/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e).*
