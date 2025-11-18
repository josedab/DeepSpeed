# Performance Analysis and Optimization

**Analysis Commit:** [`4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`](https://github.com/deepspeedai/DeepSpeed/tree/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e)

## What You'll Learn

- Key performance metrics and how to interpret them
- Using FLOPs profiler and wall-clock breakdown
- Common bottlenecks in distributed training
- Memory optimization techniques
- AutoTuning framework for automatic configuration
- Performance regression detection strategies

## Introduction

Training large models efficiently requires understanding where time and resources go. DeepSpeed provides tools to profile, analyze, and optimize training performance. In this post, we explore these tools and how to identify and fix bottlenecks.

## Key Performance Metrics

### Throughput
- **Samples/second**: Primary metric for training speed
- **Tokens/second**: For language models (samples × sequence_length)
- **TFLOPs**: Actual computation throughput

### Efficiency
- **MFU (Model FLOPs Utilization)**: Actual TFLOPs / Peak hardware TFLOPs
- **Memory efficiency**: Active memory vs. total allocation

### Communication
- **Bandwidth utilization**: Achieved vs. available network bandwidth
- **Communication/Computation ratio**: Time spent communicating vs. computing

## FLOPs Profiler

DeepSpeed's FLOPs profiler measures computational intensity:

```python
from deepspeed.profiling.flops_profiler import FlopsProfiler

profiler = FlopsProfiler(model)

# Profile a step
profiler.start_profile()
output = model(input_ids)
loss = criterion(output, labels)
loss.backward()
profiler.stop_profile()

# Get results
flops = profiler.get_total_flops()
macs = profiler.get_total_macs()
params = profiler.get_total_params()

profiler.print_model_profile()
profiler.end_profile()
```

[Source: `deepspeed/profiling/flops_profiler/profiler.py`](https://github.com/deepspeedai/DeepSpeed/blob/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e/deepspeed/profiling/flops_profiler/profiler.py)

### Configuration-Based Profiling

```json
{
    "flops_profiler": {
        "enabled": true,
        "profile_step": 10,
        "module_depth": 2,
        "top_modules": 5,
        "detailed": true,
        "output_file": "flops_profile.txt"
    }
}
```

### Sample Output

```
-------------------------- DeepSpeed Flops Profiler --------------------------
Profile Summary at step 10:
Notations:
  params - total number of parameters
  MACs - multiply-accumulate operations
  FLOPs - floating-point operations

Model Profile:
Module                          MACs         Params    Latency(ms)
──────────────────────────────────────────────────────────────────
Total                       1.29T(100%)   7.00B(100%)      124.53
├─ TransformerBlock[0]     40.33G(3.1%)  218.1M(3.1%)        3.89
│  ├─ SelfAttention        26.84G(2.1%)  100.7M(1.4%)        2.12
│  │  ├─ QKV Linear        20.13G(1.6%)   75.5M(1.1%)        1.34
│  │  └─ Output Linear      6.71G(0.5%)   25.2M(0.4%)        0.78
│  └─ MLP                  13.49G(1.0%)  117.4M(1.7%)        1.77
...

Per GPU:
  Total FLOPs: 2.59 TFLOPs
  FWD FLOPs: 1.29 TFLOPs
  BWD FLOPs: 2.59 TFLOPs (assumes 2x FWD)
  Latency: 124.53 ms
  TFLOP/s: 20.8
```

## Wall-Clock Breakdown

Understand where time goes:

```json
{
    "wall_clock_breakdown": true
}
```

```python
# After training
engine.wall_clock_breakdown()
```

### Output

```
Wall Clock Breakdown:
  forward:                   45.2%
  backward:                  38.1%
  backward_inner:            35.2%
  backward_allreduce:         2.9%
  step:                      12.4%
  data_loading:               4.3%

Communication Breakdown:
  all_reduce:                 6.2%
  reduce_scatter:             3.1%
  all_gather:                 2.8%
```

## Common Bottlenecks

### 1. Communication Overhead

**Symptom:** High `backward_allreduce` time

**Diagnosis:**
```python
# Check communication efficiency
comm_time = engine.timers['backward_allreduce'].elapsed()
compute_time = engine.timers['backward_inner'].elapsed()
comm_ratio = comm_time / compute_time
print(f"Comm/Compute ratio: {comm_ratio:.2f}")
```

**Solutions:**
- Increase batch size to improve compute/communication ratio
- Enable gradient bucketing
- Use overlap_comm

```json
{
    "zero_optimization": {
        "overlap_comm": true,
        "reduce_bucket_size": 500000000
    }
}
```

### 2. Memory Fragmentation

**Symptom:** OOM with free memory available

**Diagnosis:**
```python
from deepspeed.runtime.utils import see_memory_usage
see_memory_usage("Before forward", force=True)
```

**Solutions:**
```json
{
    "zero_optimization": {
        "contiguous_gradients": true,
        "stage3_gather_16bit_weights_on_model_save": true
    }
}
```

### 3. Data Loading Bottleneck

**Symptom:** GPU utilization fluctuates

**Diagnosis:**
```python
# Check data loading time
if engine.wall_clock_breakdown():
    data_time = engine.timers['data_loading'].elapsed()
    print(f"Data loading: {data_time}ms")
```

**Solutions:**
- Increase DataLoader workers
- Use pin_memory
- Pre-fetch to GPU

```python
dataloader = DataLoader(
    dataset,
    batch_size=batch_size,
    num_workers=8,
    pin_memory=True,
    prefetch_factor=4
)
```

### 4. Low GPU Utilization

**Symptom:** MFU below 30%

**Diagnosis:**
```python
# Calculate MFU
flops_per_iter = profiler.get_total_flops()
time_per_iter = engine.timers['step'].elapsed() / 1000  # seconds
achieved_tflops = flops_per_iter / time_per_iter / 1e12

# A100: 312 TFLOPS FP16 peak
peak_tflops = 312
mfu = achieved_tflops / peak_tflops
print(f"MFU: {mfu:.1%}")
```

**Solutions:**
- Increase micro-batch size
- Use fused operations
- Enable flash attention

## Memory Optimization Techniques

### 1. Activation Checkpointing

Trade compute for memory:

```json
{
    "activation_checkpointing": {
        "partition_activations": true,
        "contiguous_memory_optimization": true,
        "cpu_checkpointing": false,
        "number_checkpoints": null
    }
}
```

```python
# Manual checkpointing for specific layers
from deepspeed.runtime.activation_checkpointing import checkpoint

class TransformerBlock(nn.Module):
    def forward(self, x):
        # Checkpoint attention
        attn_out = checkpoint(self.attention, x)
        # Checkpoint MLP
        mlp_out = checkpoint(self.mlp, attn_out)
        return mlp_out
```

### 2. ZeRO Stage Selection

Memory vs. communication trade-off:

| Scenario | Recommendation |
|----------|----------------|
| Model fits in GPU | Stage 0-1 |
| Gradient memory issues | Stage 2 |
| Model doesn't fit | Stage 3 |
| Nothing fits | Stage 3 + Offloading |

### 3. Bucket Sizing

Tune for your network:

```json
{
    "zero_optimization": {
        "reduce_bucket_size": 500000000,
        "allgather_bucket_size": 500000000
    }
}
```

- **Larger buckets**: Better bandwidth utilization, more latency
- **Smaller buckets**: More overlap, less bandwidth efficiency

## AutoTuning Framework

Let DeepSpeed find optimal configuration:

```json
{
    "autotuning": {
        "enabled": true,
        "results_dir": "autotuning_results",
        "exps_dir": "autotuning_exps",
        "overwrite": true,
        "metric": "throughput",

        "arg_mappings": {
            "train_batch_size": "train_batch_size",
            "train_micro_batch_size_per_gpu": "micro_batch_per_gpu"
        },

        "tuner_type": "model_based",
        "tuner_early_stopping": 5,

        "space": {
            "zero_stage": [0, 1, 2, 3],
            "train_micro_batch_size_per_gpu": [4, 8, 16, 32],
            "gradient_accumulation_steps": [1, 2, 4, 8]
        }
    }
}
```

[Source: `deepspeed/autotuning/autotuner.py`](https://github.com/deepspeedai/DeepSpeed/blob/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e/deepspeed/autotuning/autotuner.py)

### Running AutoTuning

```bash
deepspeed --autotuning run train.py --deepspeed_config ds_config.json
```

### Results

```
AutoTuning Results:
Best Configuration:
  - train_micro_batch_size_per_gpu: 16
  - gradient_accumulation_steps: 2
  - zero_stage: 2

Performance:
  - Throughput: 3450 samples/s
  - Memory: 45.2 GB/GPU
  - Time per step: 234 ms

Comparison:
  Default: 2100 samples/s
  Tuned:   3450 samples/s (+64%)
```

## Performance Monitoring

### TensorBoard Integration

```json
{
    "tensorboard": {
        "enabled": true,
        "output_path": "tb_logs",
        "job_name": "my_training"
    }
}
```

Logged metrics:
- Training loss
- Learning rate
- Loss scale (FP16)
- Gradient norm
- Throughput

### Weights & Biases Integration

```json
{
    "wandb": {
        "enabled": true,
        "project": "my_project",
        "group": "experiment_1"
    }
}
```

## Performance Tuning Checklist

### Quick Wins

- [ ] Enable `overlap_comm`
- [ ] Use `contiguous_gradients`
- [ ] Set appropriate `reduce_bucket_size`
- [ ] Enable fused optimizers

### Memory Optimization

- [ ] Choose appropriate ZeRO stage
- [ ] Enable activation checkpointing if OOM
- [ ] Use offloading for very large models
- [ ] Check for memory leaks with `see_memory_usage()`

### Communication Optimization

- [ ] Verify network bandwidth
- [ ] Adjust bucket sizes for your network
- [ ] Consider ZeRO++ for hierarchical partitioning
- [ ] Use gradient compression if bandwidth-limited

### Compute Optimization

- [ ] Maximize micro-batch size
- [ ] Use fused operations (Adam, layer norm)
- [ ] Enable flash attention
- [ ] Profile and optimize custom ops

## Benchmarking

### Throughput Benchmark

```python
from deepspeed.utils import ThroughputTimer

timer = ThroughputTimer(
    batch_size=batch_size * world_size,
    num_workers=world_size,
    start_step=2,  # Skip warmup
    steps_per_output=10
)

for step, batch in enumerate(dataloader):
    timer.start()
    loss = engine(batch)
    engine.backward(loss)
    engine.step()
    timer.stop()
```

### Memory Benchmark

```python
from deepspeed.runtime.utils import see_memory_usage

see_memory_usage("Initial", force=True)

engine, _, _, _ = deepspeed.initialize(...)
see_memory_usage("After init", force=True)

for batch in dataloader:
    loss = engine(batch)
    see_memory_usage("After forward", force=True)

    engine.backward(loss)
    see_memory_usage("After backward", force=True)

    engine.step()
    see_memory_usage("After step", force=True)

    break  # Single iteration
```

## Performance Regression Detection

### Baseline Recording

```python
# Record baseline metrics
baseline = {
    'throughput': 3450,
    'memory_peak': 45.2,
    'step_time': 234
}

# After changes, compare
current = measure_performance()
for metric in baseline:
    change = (current[metric] - baseline[metric]) / baseline[metric]
    if abs(change) > 0.05:  # 5% threshold
        print(f"REGRESSION: {metric} changed by {change:.1%}")
```

### CI Integration

```yaml
# .github/workflows/perf-test.yml
- name: Performance test
  run: |
    python benchmark.py --config baseline.json
    python compare_perf.py --baseline results/baseline.json --current results/current.json --threshold 0.05
```

## Key Takeaways

1. **Profile first, optimize second** - Use FLOPs profiler and wall-clock breakdown
2. **Communication often dominates** - Overlap and bucket for efficiency
3. **Memory optimization is trade-off** - More memory = less communication
4. **AutoTuning saves time** - Let DeepSpeed find optimal config
5. **Monitor continuously** - Catch regressions early

## What's Next

We've covered performance analysis and optimization. In the final post, we'll explore observability and production operations—logging, monitoring, debugging, and deployment considerations.

---

*This post is part of a 6-part series on DeepSpeed internals. Based on commit [`4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`](https://github.com/deepspeedai/DeepSpeed/tree/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e).*
