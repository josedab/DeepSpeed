# Observability and Production Operations

**Analysis Commit:** [`4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`](https://github.com/deepspeedai/DeepSpeed/tree/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e)

## What You'll Learn

- Logging infrastructure and rank-aware patterns
- Monitoring backends (TensorBoard, WandB, CSV, Comet)
- Checkpoint management and recovery strategies
- Debugging distributed training issues
- Production deployment considerations

## Introduction

Training large models in production requires robust observability. DeepSpeed provides comprehensive logging, monitoring, and checkpoint infrastructure. In this final post, we explore these production-ready capabilities.

## Logging Infrastructure

DeepSpeed uses a centralized logging system with rank awareness:

```python
from deepspeed.utils import logger

# Standard logging
logger.info("Starting training")
logger.warning("Low GPU memory")

# Rank-aware logging (only rank 0 logs)
from deepspeed.utils.logging import log_dist

log_dist("Epoch complete", ranks=[0])  # Only rank 0
log_dist("All ranks ready", ranks=[-1])  # All ranks
```

[Source: `deepspeed/utils/logging.py`](https://github.com/deepspeedai/DeepSpeed/blob/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e/deepspeed/utils/logging.py)

### Logger Configuration

```python
from deepspeed.utils.logging import LoggerFactory

# Create logger with formatting
logger = LoggerFactory.create_logger(
    name="my_training",
    level=logging.INFO
)

# Output format: [2024-01-15 10:30:45] [INFO] [my_training.py:42:train] Message
```

### Warning Deduplication

```python
from deepspeed.utils.logging import warning_once

# Only logs once per unique message
for step in range(1000):
    if memory_low:
        warning_once("Memory pressure detected - consider reducing batch size")
```

## Monitoring Backends

DeepSpeed supports multiple monitoring backends simultaneously:

```json
{
    "tensorboard": {
        "enabled": true,
        "output_path": "logs/tensorboard",
        "job_name": "gpt_training"
    },

    "wandb": {
        "enabled": true,
        "project": "llm_training",
        "group": "experiment_1",
        "team": "ml_team"
    },

    "csv_monitor": {
        "enabled": true,
        "output_path": "logs/csv",
        "job_name": "run_001"
    },

    "comet": {
        "enabled": true,
        "project": "llm_training",
        "api_key": "${COMET_API_KEY}"
    }
}
```

[Source: `deepspeed/monitor/config.py`](https://github.com/deepspeedai/DeepSpeed/blob/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e/deepspeed/monitor/config.py)

### MonitorMaster Architecture

```python
class MonitorMaster:
    """Central hub for all monitoring backends"""

    def __init__(self, config):
        self.monitors = []

        if config.tensorboard.enabled:
            self.monitors.append(TensorBoardMonitor(config.tensorboard))
        if config.wandb.enabled:
            self.monitors.append(WandbMonitor(config.wandb))
        # ... other monitors

    def write_events(self, events):
        """Write to all enabled monitors"""
        for monitor in self.monitors:
            monitor.write_events(events)
```

### Custom Metrics

```python
# Log custom metrics
engine.monitor.write_events([
    ("Train/custom_metric", value, engine.global_steps),
    ("Train/grad_norm", grad_norm, engine.global_steps)
])
```

## Checkpoint Management

### Automatic Checkpointing

```python
# Training loop with checkpointing
for epoch in range(num_epochs):
    for step, batch in enumerate(dataloader):
        loss = engine(batch)
        engine.backward(loss)
        engine.step()

        # Checkpoint every 1000 steps
        if step % 1000 == 0:
            engine.save_checkpoint(
                save_dir="checkpoints",
                tag=f"step_{engine.global_steps}"
            )
```

### Checkpoint Contents

```
checkpoints/
├── step_1000/
│   ├── mp_rank_00_model_states.pt    # Model weights
│   ├── zero_pp_rank_0_mp_rank_00_optim_states.pt  # Optimizer
│   ├── scheduler.pt                   # LR scheduler
│   └── latest                         # Tag file
└── latest -> step_1000/
```

### Loading Checkpoints

```python
# Resume training
engine.load_checkpoint(
    load_dir="checkpoints",
    tag="step_1000"
)

# Or load latest
engine.load_checkpoint(load_dir="checkpoints")  # Uses 'latest' tag
```

### Checkpoint Conversion

```python
# Convert ZeRO checkpoint to standard PyTorch
from deepspeed.utils.zero_to_fp32 import (
    get_fp32_state_dict_from_zero_checkpoint,
    convert_zero_checkpoint_to_fp32_state_dict
)

# Load as state dict
state_dict = get_fp32_state_dict_from_zero_checkpoint("checkpoints/step_1000")

# Or convert and save
convert_zero_checkpoint_to_fp32_state_dict(
    "checkpoints/step_1000",
    "model.pt"
)
```

### Universal Checkpointing

Load checkpoints with different parallelism:

```python
# Saved with 8 GPUs, load with 4
engine.load_checkpoint(
    load_dir="checkpoints",
    load_universal=True
)
```

## Debugging Distributed Training

### Environment Report

```bash
# System capabilities report
ds_report
```

Output includes:
- PyTorch version and CUDA support
- Available accelerators
- Installed DeepSpeed ops
- Network configuration

### Common Issues

#### Issue 1: Rank Mismatch

**Symptom:** Hangs during initialization

**Debug:**
```python
import deepspeed.comm as dist

print(f"Rank {dist.get_rank()} of {dist.get_world_size()} ready")
dist.barrier()
print(f"Rank {dist.get_rank()} passed barrier")
```

**Solution:** Check MASTER_ADDR, MASTER_PORT, and world_size

#### Issue 2: Gradient Overflow

**Symptom:** Loss becomes NaN

**Debug:**
```python
# Enable overflow detection logging
from deepspeed.runtime.utils import CheckOverflow

overflow_checker = CheckOverflow(engine.optimizer.param_groups)
if overflow_checker.check():
    print(f"Overflow detected at step {engine.global_steps}")
```

**Solution:** Adjust loss scale parameters
```json
{
    "fp16": {
        "initial_scale_power": 12,
        "loss_scale_window": 500
    }
}
```

#### Issue 3: Memory Leaks

**Symptom:** Memory grows over time

**Debug:**
```python
from deepspeed.runtime.utils import see_memory_usage

for step, batch in enumerate(dataloader):
    see_memory_usage(f"Step {step} start", force=True)
    loss = engine(batch)
    see_memory_usage(f"Step {step} after forward", force=True)
    engine.backward(loss)
    engine.step()

    if step % 100 == 0:
        import gc
        gc.collect()
        torch.cuda.empty_cache()
```

**Solution:** Check for tensor retention, enable contiguous_gradients

#### Issue 4: Slow Data Loading

**Symptom:** GPU utilization drops periodically

**Debug:**
```python
import time

for batch in dataloader:
    data_start = time.time()
    batch = batch.to(device)
    data_time = time.time() - data_start

    compute_start = time.time()
    loss = engine(batch)
    engine.backward(loss)
    engine.step()
    compute_time = time.time() - compute_start

    print(f"Data: {data_time:.3f}s, Compute: {compute_time:.3f}s")
```

### Debug Mode

```python
# Enable verbose logging
import deepspeed
deepspeed.utils.logging.set_log_level_from_string("debug")

# Or via environment
# export DEEPSPEED_LOG_LEVEL=debug
```

## Production Deployment

### Resource Planning

```python
# Calculate memory requirements
def estimate_memory(params_billions, precision, zero_stage):
    params = params_billions * 1e9
    bytes_per_param = 2 if precision == "fp16" else 4

    # Base memory
    model_memory = params * bytes_per_param
    gradient_memory = params * bytes_per_param
    optimizer_memory = params * 12  # Adam with FP32 master

    total = model_memory + gradient_memory + optimizer_memory

    # ZeRO reduction
    if zero_stage == 1:
        total = model_memory + gradient_memory + optimizer_memory / world_size
    elif zero_stage == 2:
        total = model_memory + (gradient_memory + optimizer_memory) / world_size
    elif zero_stage == 3:
        total = (model_memory + gradient_memory + optimizer_memory) / world_size

    return total / 1e9  # GB

# Example: 7B model, FP16, ZeRO-3, 8 GPUs
memory_per_gpu = estimate_memory(7, "fp16", 3)  # ~14 GB
```

### Fault Tolerance

```python
# Checkpoint on signal
import signal

def save_on_signal(signum, frame):
    engine.save_checkpoint("checkpoints", tag="emergency")
    exit(0)

signal.signal(signal.SIGTERM, save_on_signal)
signal.signal(signal.SIGINT, save_on_signal)

# Periodic checkpoints
checkpoint_interval = 1000
for step in range(total_steps):
    # Training
    ...

    # Checkpoint
    if step % checkpoint_interval == 0:
        engine.save_checkpoint("checkpoints", tag=f"step_{step}")

        # Clean old checkpoints (keep last 3)
        clean_old_checkpoints("checkpoints", keep=3)
```

### Multi-Node Deployment

```bash
# Using DeepSpeed launcher
deepspeed --hostfile hostfile.txt \
          --master_addr 10.0.0.1 \
          --master_port 29500 \
          train.py --deepspeed_config ds_config.json

# hostfile.txt
10.0.0.1 slots=8
10.0.0.2 slots=8
10.0.0.3 slots=8
10.0.0.4 slots=8
```

### Container Deployment

```dockerfile
FROM nvcr.io/nvidia/pytorch:24.03-py3

# Install DeepSpeed
RUN pip install deepspeed

# Pre-compile ops (optional, for faster startup)
RUN DS_BUILD_OPS=1 pip install deepspeed --force-reinstall

# Copy training code
COPY . /workspace
WORKDIR /workspace

CMD ["deepspeed", "train.py", "--deepspeed_config", "ds_config.json"]
```

### Kubernetes/Slurm Integration

```yaml
# Kubernetes example
apiVersion: kubeflow.org/v1
kind: PyTorchJob
metadata:
  name: deepspeed-training
spec:
  pytorchReplicaSpecs:
    Worker:
      replicas: 4
      template:
        spec:
          containers:
            - name: pytorch
              image: my-deepspeed-image:latest
              resources:
                limits:
                  nvidia.com/gpu: 8
              command:
                - deepspeed
                - --num_gpus=8
                - train.py
```

## Health Checks

### Training Sanity Checks

```python
def training_health_check(engine, step, loss):
    issues = []

    # Loss check
    if torch.isnan(loss) or torch.isinf(loss):
        issues.append(f"Invalid loss at step {step}")

    # Learning rate check
    lr = engine.lr_scheduler.get_lr()[0]
    if lr == 0:
        issues.append(f"Learning rate is 0 at step {step}")

    # Memory check
    memory_used = torch.cuda.memory_allocated() / 1e9
    memory_total = torch.cuda.get_device_properties(0).total_memory / 1e9
    if memory_used > 0.95 * memory_total:
        issues.append(f"Memory usage critical: {memory_used:.1f}/{memory_total:.1f} GB")

    # Gradient check
    for name, param in engine.module.named_parameters():
        if param.grad is not None:
            grad_norm = param.grad.norm().item()
            if grad_norm > 1000:
                issues.append(f"Large gradient in {name}: {grad_norm:.1f}")

    return issues

# Usage
issues = training_health_check(engine, step, loss)
if issues:
    for issue in issues:
        logger.warning(issue)
```

### Alerting

```python
def alert_if_needed(issues):
    if not issues:
        return

    # Slack webhook
    import requests
    webhook_url = os.environ.get('SLACK_WEBHOOK')
    if webhook_url:
        message = "\n".join(issues)
        requests.post(webhook_url, json={"text": f"Training Alert:\n{message}"})

    # Email
    # send_email(issues)
```

## Best Practices Summary

### Logging
- Use rank-aware logging for distributed training
- Deduplicate warnings
- Set appropriate log levels for production

### Monitoring
- Enable multiple backends for redundancy
- Log custom metrics for your use case
- Monitor memory and throughput trends

### Checkpointing
- Save frequently enough to minimize lost work
- Clean old checkpoints to save storage
- Test checkpoint loading before long runs

### Debugging
- Use ds_report for environment issues
- Add barriers to find hanging ranks
- Monitor memory growth for leaks

### Production
- Plan resources carefully
- Implement fault tolerance
- Use containers for reproducibility
- Add health checks and alerting

## Key Takeaways

1. **Rank-aware logging prevents duplication** - Use log_dist for distributed training
2. **Multiple monitoring backends provide resilience** - TensorBoard + WandB + CSV
3. **Checkpointing is critical** - Save frequently, clean old, test recovery
4. **Debug systematically** - Use barriers, memory tracking, gradient checks
5. **Production requires planning** - Resources, fault tolerance, containers

## Conclusion

This concludes our 6-part series on DeepSpeed internals. We've covered:

1. **Architecture** - Composition-based design and core abstractions
2. **ZeRO** - Memory optimization through partitioning
3. **Patterns** - Design patterns that make DeepSpeed extensible
4. **Integration** - Working with frameworks and custom extensions
5. **Performance** - Profiling and optimization strategies
6. **Operations** - Logging, monitoring, and production deployment

DeepSpeed is a sophisticated system that balances flexibility with performance. Understanding its internals helps you use it effectively and contribute improvements.

## References

- [DeepSpeed GitHub](https://github.com/deepspeedai/DeepSpeed)
- [DeepSpeed Documentation](https://www.deepspeed.ai/)
- [DeepSpeed Tutorials](https://www.deepspeed.ai/tutorials/)

---

*This post is part of a 6-part series on DeepSpeed internals. Based on commit [`4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`](https://github.com/deepspeedai/DeepSpeed/tree/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e).*
