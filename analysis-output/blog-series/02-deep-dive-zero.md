# Deep Dive: ZeRO Memory Optimization

**Analysis Commit:** [`4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`](https://github.com/deepspeedai/DeepSpeed/tree/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e)

## What You'll Learn

- Why memory redundancy is the enemy of large model training
- How ZeRO partitions optimizer states, gradients, and parameters
- The communication patterns that make ZeRO efficient
- When to use each ZeRO stage and the trade-offs involved
- How offloading extends ZeRO to CPU and NVMe

## Introduction

In the previous post, we explored DeepSpeed's architecture. Now we dive into its signature innovation: ZeRO (Zero Redundancy Optimizer). ZeRO enables training models that are 8x larger than data parallelism allows, with the same hardware.

Let's understand exactly how it works.

## The Redundancy Problem

In standard data parallelism, every GPU holds a complete copy of:

```
┌─────────────────────────────────────┐
│          Per-GPU Memory             │
├─────────────────────────────────────┤
│ Model Parameters (FP16)     = 2Φ    │
│ Gradients (FP16)            = 2Φ    │
│ Optimizer States            = KΦ    │
│   - Momentum (FP32)         = 4Φ    │
│   - Variance (FP32)         = 4Φ    │
│   - Master weights (FP32)   = 4Φ    │
├─────────────────────────────────────┤
│ Total                       = 16Φ   │
└─────────────────────────────────────┘
(Φ = number of parameters)
```

For Adam with FP16 training, that's **16 bytes per parameter**. A 7B model needs 112 GB per GPU—more than an A100's 80 GB.

Here's the insight: if we have 8 GPUs, we're storing the optimizer states 8 times. That's 7 redundant copies!

## ZeRO Stage 1: Partition Optimizer States

Stage 1 partitions optimizer states across ranks. Each rank only holds 1/N of the states:

```mermaid
flowchart LR
    subgraph Standard DP
        GPU0_std[GPU 0: All States]
        GPU1_std[GPU 1: All States]
        GPU2_std[GPU 2: All States]
    end

    subgraph ZeRO Stage 1
        GPU0_z1[GPU 0: States 1/3]
        GPU1_z1[GPU 1: States 2/3]
        GPU2_z1[GPU 2: States 3/3]
    end
```

### Implementation

In `stage_1_and_2.py`, states are assigned to ranks:

```python
class DeepSpeedZeroOptimizer:
    def _partition_optimizer_states(self):
        # Assign each parameter group to a rank
        for i, param_group in enumerate(self.optimizer.param_groups):
            owning_rank = i % self.dp_world_size

            if owning_rank == self.dp_rank:
                # This rank owns this parameter group
                self.local_param_groups.append(param_group)

    def step(self):
        # Only update parameters we own
        for param_group in self.local_param_groups:
            for p in param_group['params']:
                if p.grad is not None:
                    # Optimizer update (momentum, variance, etc.)
                    self.base_optimizer.step_for_param(p)

        # Broadcast updated parameters to all ranks
        self._broadcast_updated_params()
```

[Source: `deepspeed/runtime/zero/stage_1_and_2.py:486-650`](https://github.com/deepspeedai/DeepSpeed/blob/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e/deepspeed/runtime/zero/stage_1_and_2.py#L486-L650)

### Memory Savings

With 8 GPUs, optimizer states drop from 12Φ to 1.5Φ per GPU—a 4x reduction for Adam.

## ZeRO Stage 2: Add Gradient Partitioning

Stage 2 builds on Stage 1 by also partitioning gradients:

```python
class DeepSpeedZeroOptimizer:
    def __init__(self, ...):
        # Register hooks to intercept gradients
        for param in self.module.parameters():
            param.register_hook(self._gradient_hook)

    def _gradient_hook(self, grad):
        # ReduceScatter instead of AllReduce
        # Each rank gets only its partition of the gradient

        # Determine which partition this gradient belongs to
        partition = self._get_partition(param)

        if self.reduce_scatter:
            # Each rank gets 1/N of the reduced gradient
            output = torch.empty(grad.numel() // self.world_size)
            dist.reduce_scatter(output, grad.split(self.world_size))
        else:
            # Traditional AllReduce, then discard non-owned parts
            dist.all_reduce(grad)

        return grad if self._owns_param(param) else None
```

[Source: `deepspeed/runtime/zero/stage_1_and_2.py:979-1390`](https://github.com/deepspeedai/DeepSpeed/blob/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e/deepspeed/runtime/zero/stage_1_and_2.py#L979-L1390)

### ReduceScatter vs AllReduce

The key optimization is using ReduceScatter instead of AllReduce:

```
AllReduce (Stage 1):
GPU 0: [1,2,3,4] → AllReduce → GPU 0: [10,20,30,40]
GPU 1: [2,3,4,5] → AllReduce → GPU 1: [10,20,30,40]
GPU 2: [3,4,5,6] → AllReduce → GPU 2: [10,20,30,40]
GPU 3: [4,5,6,7] → AllReduce → GPU 3: [10,20,30,40]
(Each GPU has full result, but only uses 1/4)

ReduceScatter (Stage 2):
GPU 0: [1,2,3,4] → ReduceScatter → GPU 0: [10]     (owns part 0)
GPU 1: [2,3,4,5] → ReduceScatter → GPU 1: [20]     (owns part 1)
GPU 2: [3,4,5,6] → ReduceScatter → GPU 2: [30]     (owns part 2)
GPU 3: [4,5,6,7] → ReduceScatter → GPU 3: [40]     (owns part 3)
(50% less communication!)
```

### Memory Savings

Stage 2 achieves 8x memory reduction—gradients now only stored for owned parameters.

## ZeRO Stage 3: Full Parameter Partitioning

Stage 3 goes all the way: even parameters are partitioned. But we need them for forward and backward passes.

The solution: **AllGather before use, release after.**

```mermaid
sequenceDiagram
    participant L as Layer
    participant G0 as GPU 0
    participant G1 as GPU 1
    participant G2 as GPU 2

    Note over L,G2: Forward Pass

    L->>G0: Need full weights
    G0->>G1: AllGather
    G1->>G2: AllGather
    G2->>G0: (Complete)

    Note over G0,G2: All GPUs have full weights

    L->>G0: Compute forward
    G0->>G0: Release weights

    Note over L,G2: Backward Pass (same pattern)
```

### Parameter States

Stage 3 tracks parameter availability with a state machine:

```python
class ZeroParamStatus:
    NOT_AVAILABLE = 0    # Partitioned, not in GPU memory
    INFLIGHT = 1         # AllGather in progress
    AVAILABLE = 2        # Full parameter gathered

class Init:
    def __init__(self, ...):
        # All parameters start partitioned
        for param in module.parameters():
            param.ds_status = ZeroParamStatus.NOT_AVAILABLE
            param.ds_numel = param.numel()
            param.ds_shape = param.shape

            # Only store local partition
            local_size = param.numel() // world_size
            param.data = param.data.narrow(0, rank * local_size, local_size)
```

[Source: `deepspeed/runtime/zero/partition_parameters.py:1828-1880`](https://github.com/deepspeedai/DeepSpeed/blob/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e/deepspeed/runtime/zero/partition_parameters.py#L1828-L1880)

### Prefetching

To hide latency, Stage 3 prefetches parameters for upcoming layers:

```python
class DeepSpeedZeroOptimizer_Stage3:
    def _prefetch_params(self, layers_to_prefetch):
        for layer in layers_to_prefetch:
            for param in layer.parameters():
                if param.ds_status == ZeroParamStatus.NOT_AVAILABLE:
                    # Start async AllGather
                    handle = dist.all_gather(
                        output_tensor,
                        param.data,
                        async_op=True
                    )
                    param.ds_status = ZeroParamStatus.INFLIGHT
                    param.ds_handle = handle

    def _wait_for_params(self, layer):
        for param in layer.parameters():
            if param.ds_status == ZeroParamStatus.INFLIGHT:
                param.ds_handle.wait()
                param.ds_status = ZeroParamStatus.AVAILABLE
```

[Source: `deepspeed/runtime/zero/stage3.py:1800-1900`](https://github.com/deepspeedai/DeepSpeed/blob/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e/deepspeed/runtime/zero/stage3.py#L1800-L1900)

### Memory Savings

Stage 3 achieves linear memory reduction with ranks. With 64 GPUs, you can train a model 64x larger than fits on one GPU.

## Offloading: Extending to CPU and NVMe

Even with Stage 3, GPU memory may not be enough. Offloading moves state to cheaper storage:

### CPU Offloading

```json
{
    "zero_optimization": {
        "stage": 3,
        "offload_optimizer": {
            "device": "cpu",
            "pin_memory": true
        },
        "offload_param": {
            "device": "cpu",
            "pin_memory": true
        }
    }
}
```

```python
class DeepSpeedZeRoOffload:
    def __init__(self, ...):
        # Create pinned CPU memory for fast transfers
        self.optimizer_state_cpu = torch.empty(
            state_size,
            dtype=torch.float32,
            pin_memory=True
        )

    def step(self):
        # Copy gradients to CPU
        self.grad_cpu.copy_(self.grad_gpu, non_blocking=True)

        # Optimizer step on CPU
        self.cpu_optimizer.step()

        # Copy updated params back to GPU
        self.param_gpu.copy_(self.param_cpu, non_blocking=True)
```

[Source: `deepspeed/runtime/zero/parameter_offload.py`](https://github.com/deepspeedai/DeepSpeed/blob/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e/deepspeed/runtime/zero/parameter_offload.py)

### NVMe Offloading (ZeRO-Infinity)

For even larger models, offload to NVMe:

```json
{
    "zero_optimization": {
        "stage": 3,
        "offload_optimizer": {
            "device": "nvme",
            "nvme_path": "/local_nvme"
        }
    }
}
```

This uses DeepSpeed's async I/O engine for parallel tensor transfers.

## Communication Patterns Summary

| Stage | Gradient Communication | Parameter Communication |
|-------|----------------------|------------------------|
| 0 | AllReduce | None |
| 1 | AllReduce | Broadcast (after update) |
| 2 | ReduceScatter | AllGather (before broadcast) |
| 3 | ReduceScatter | AllGather (before each layer) |

## When to Use Each Stage

### Stage 1
- **Use when:** Memory pressure is moderate, communication bandwidth is limited
- **Trade-off:** 4x memory savings, minimal communication overhead
- **Good for:** Medium models (7B-13B) on smaller clusters

### Stage 2
- **Use when:** Need more memory savings, have good interconnect
- **Trade-off:** 8x memory savings, ReduceScatter adds some latency
- **Good for:** Large models (13B-70B) on well-connected clusters

### Stage 3
- **Use when:** Model doesn't fit in GPU memory even with Stage 2
- **Trade-off:** Maximum memory savings, highest communication
- **Good for:** Very large models (70B+) or limited GPU memory

### Offloading
- **Use when:** Even Stage 3 isn't enough
- **Trade-off:** Uses slower CPU/NVMe, significant throughput impact
- **Good for:** Extreme scale or limited hardware

## Configuration Deep Dive

Complete Stage 2 configuration with tuning options:

```json
{
    "zero_optimization": {
        "stage": 2,

        // Communication optimizations
        "overlap_comm": true,
        "reduce_scatter": true,
        "reduce_bucket_size": 5e8,
        "allgather_bucket_size": 5e8,

        // Gradient handling
        "contiguous_gradients": true,
        "round_robin_gradients": true
    }
}
```

### Key Parameters

- **`overlap_comm`**: Overlap communication with backward computation
- **`reduce_scatter`**: Use ReduceScatter instead of AllReduce (Stage 2+)
- **`reduce_bucket_size`**: Fuse gradients for efficient communication
- **`contiguous_gradients`**: Copy gradients to contiguous buffer

## Performance Characteristics

### Memory Efficiency by Stage

```
Model: 13B parameters, 8 GPUs

Standard DP: 208 GB/GPU (doesn't fit)
ZeRO-1:      52 GB/GPU  (tight fit)
ZeRO-2:      26 GB/GPU  (comfortable)
ZeRO-3:      3.3 GB/GPU (lots of headroom)
```

### Communication Overhead

```
Stage 0: Baseline
Stage 1: +10% (broadcast after update)
Stage 2: Same as baseline (ReduceScatter = AllReduce)
Stage 3: +50-100% (AllGather for each layer)
```

## Common Issues and Solutions

### Issue: Training slower with Stage 3

**Cause:** AllGather latency not hidden
**Solution:**
```json
{
    "zero_optimization": {
        "stage3_prefetch_bucket_size": 5e7,
        "stage3_param_persistence_threshold": 1e5
    }
}
```

### Issue: OOM with CPU offloading

**Cause:** Not enough CPU memory
**Solution:** Use NVMe offloading or reduce batch size

### Issue: Gradient overflow with FP16

**Cause:** Loss scaling issues
**Solution:**
```json
{
    "fp16": {
        "initial_scale_power": 12,
        "loss_scale_window": 500
    }
}
```

## Key Takeaways

1. **Redundancy is the enemy** - Standard DP wastes memory on copies
2. **ZeRO partitions intelligently** - Each stage partitions more state
3. **Communication vs. memory trade-off** - Higher stages = more communication
4. **Prefetching hides latency** - Overlap computation with communication
5. **Offloading extends capacity** - CPU and NVMe when GPU isn't enough

## What's Next

We've seen how ZeRO optimizes memory. But DeepSpeed uses many other patterns—from module injection to hardware abstraction. In the next post, we'll explore these design patterns and how they make DeepSpeed extensible.

## References

- [ZeRO Paper](https://arxiv.org/abs/1910.02054)
- [ZeRO-Infinity Paper](https://arxiv.org/abs/2104.07857)
- [DeepSpeed ZeRO Tutorial](https://www.deepspeed.ai/tutorials/zero/)

---

*This post is part of a 6-part series on DeepSpeed internals. Based on commit [`4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`](https://github.com/deepspeedai/DeepSpeed/tree/4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e).*
