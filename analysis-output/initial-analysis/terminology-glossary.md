# DeepSpeed Terminology Glossary

**Commit SHA:** `4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`

## Core Concepts

### ZeRO (Zero Redundancy Optimizer)

A family of memory optimization techniques that partition training state across data-parallel ranks.

| Stage | What's Partitioned | Memory Reduction |
|-------|-------------------|------------------|
| **Stage 1** | Optimizer states | 4x |
| **Stage 2** | Optimizer states + Gradients | 8x |
| **Stage 3** | Optimizer states + Gradients + Parameters | Linear with ranks |

**Key insight**: Instead of replicating all state on each GPU, partition it and communicate when needed.

### 3D Parallelism

Combination of three parallelism strategies for extreme scale:

1. **Data Parallelism (DP)** - Replicate model, split data
2. **Tensor Parallelism (TP)** - Split layers across GPUs
3. **Pipeline Parallelism (PP)** - Split model into stages

### Gradient Accumulation Steps (GAS)

Number of forward/backward passes before optimizer step. Enables larger effective batch sizes.

```python
effective_batch_size = micro_batch_size * gradient_accumulation_steps * world_size
```

### Mixed Precision Training

Training with lower precision (FP16/BF16) for speed and memory, maintaining FP32 master weights for accuracy.

| Precision | Bits | Use Case |
|-----------|------|----------|
| FP32 | 32 | Master weights, critical ops |
| FP16 | 16 | Forward/backward, most ops |
| BF16 | 16 | Transformer training (more range) |
| INT8 | 8 | Inference quantization |

## Architecture Components

### DeepSpeedEngine

The main training wrapper class that orchestrates:
- Model forward/backward passes
- Gradient accumulation
- Communication (AllReduce, etc.)
- Optimizer step coordination
- Checkpointing

**Location**: `deepspeed/runtime/engine.py`

### DeepSpeedConfig

Configuration management class that:
- Parses JSON/HJSON config files
- Validates parameters
- Provides accessor methods

**Location**: `deepspeed/runtime/config.py`

### InferenceEngine

Optimized model serving engine with:
- KV cache management
- Tensor parallelism for inference
- Quantization support

**Location**: `deepspeed/inference/engine.py`

## Memory Optimization

### Activation Checkpointing

Recomputes activations during backward pass instead of storing them. Trades compute for memory.

```python
def checkpoint_function(function, *args):
    # Forward: compute and discard
    # Backward: recompute needed activations
```

### CPU Offloading

Moves optimizer states or parameters to CPU memory when not needed on GPU.

| What | When | Benefit |
|------|------|---------|
| Optimizer states | Between steps | 4x GPU memory |
| Parameters | Outside forward | Even more memory |
| Gradients | After reduce | More memory |

### NVMe Offloading

Like CPU offloading but uses SSD storage for even more capacity (ZeRO-Infinity).

### Tensor Swapping

Asynchronously moves tensors between GPU and CPU/NVMe.

## Communication Patterns

### AllReduce

Sum or average values across all ranks. Used for gradient averaging in data parallelism.

```
GPU0: [1,2,3]    →    GPU0: [6,9,12]
GPU1: [2,3,4]    →    GPU1: [6,9,12]
GPU2: [3,4,5]    →    GPU2: [6,9,12]
```

### ReduceScatter

Reduces and partitions result. Key for ZeRO-2/3 gradients.

```
GPU0: [1,2,3]    →    GPU0: [6]      (owns part 0)
GPU1: [2,3,4]    →    GPU1: [9]      (owns part 1)
GPU2: [3,4,5]    →    GPU2: [12]     (owns part 2)
```

### AllGather

Collects and broadcasts partitioned data. Key for ZeRO-3 parameters.

```
GPU0: [A]        →    GPU0: [A,B,C]
GPU1: [B]        →    GPU1: [A,B,C]
GPU2: [C]        →    GPU2: [A,B,C]
```

### Point-to-Point (P2P)

Direct send/receive between specific ranks. Used in pipeline parallelism.

## Optimizer Concepts

### Fused Optimizers

Single CUDA kernel for entire optimizer step instead of multiple Python ops.

Benefits:
- Fewer kernel launches
- Better memory access patterns
- Lower overhead

**Examples**: FusedAdam, FusedLAMB, FusedLion

### Loss Scaling

Multiplies loss by scale factor to prevent FP16 underflow. Dynamically adjusts based on overflow detection.

```python
scaled_loss = loss * loss_scale
scaled_loss.backward()
gradients /= loss_scale  # Before optimizer step
```

### Gradient Clipping

Limits gradient magnitude to prevent training instability.

## Pipeline Parallelism Terms

### Micro-batch

Smallest unit of data processed. Pipeline fills with multiple micro-batches.

### Pipeline Bubble

Idle time at pipeline start/end when stages wait for data.

### Schedule

Order of forward/backward execution. Common schedules:
- **GPipe**: All forwards, then all backwards
- **1F1B**: Interleaved forward/backward

### Stage

Model partition assigned to specific GPU(s) in pipeline.

## Tensor Parallelism Terms

### Column Parallel

Partition weight matrix by columns. Each rank computes partial output.

```
[W] = [W1 | W2 | W3]  # Split horizontally
output = concat([W1*x, W2*x, W3*x])
```

### Row Parallel

Partition weight matrix by rows. Requires input split and output reduce.

```
[W] = [W1; W2; W3]  # Split vertically
output = sum([W1*x1, W2*x2, W3*x3])
```

## Configuration Terms

### train_batch_size

Total samples across all ranks per optimizer step.

### train_micro_batch_size_per_gpu

Samples per GPU per forward pass.

### gradient_accumulation_steps

Computed as: `train_batch_size / (micro_batch * world_size)`

### world_size

Total number of processes (usually GPUs).

### local_rank

GPU index on current node (0 to GPUs_per_node-1).

### global_rank

Process index across all nodes (0 to world_size-1).

## Inference Terms

### KV Cache

Cached key/value tensors from attention layers to avoid recomputation during autoregressive generation.

### Ragged Batching

Variable-length sequences in same batch without padding waste.

### Speculative Decoding

Use small model to draft tokens, large model to verify. Speeds up generation.

## Advanced Features

### ZeRO++

Enhanced ZeRO-3 with:
- Hierarchical partitioning
- Quantized communication
- Block gradient communication

### DeepSpeed-Chat

RLHF training framework built on DeepSpeed.

### Ulysses

Sequence parallelism that partitions along sequence dimension for very long sequences.

### DeepCompile

Graph compilation with DeepSpeed optimizations via PyTorch Inductor.

## Op Builder Terms

### JIT Compilation

Just-in-time kernel compilation on first use. Default on Linux.

### Pre-compilation

Compile kernels during installation. Faster startup, required for Windows.

### Op Builder

Python class that configures and builds C++/CUDA extensions.

## Checkpoint Terms

### Sharded Checkpoint

Checkpoint split across ranks for parallel save/load.

### Universal Checkpoint

Checkpoints that can be loaded with different parallelism configurations.

### State Dict

PyTorch format for model/optimizer state serialization.

## Monitoring Terms

### FLOPs

Floating-point operations. Used to measure model compute.

### MACs

Multiply-accumulate operations. 1 MAC ≈ 2 FLOPs.

### TFLOPs

Tera (10^12) FLOPs per second. Hardware utilization metric.

### MFU

Model FLOPs Utilization. Actual vs theoretical peak performance.

## Common Abbreviations

| Abbreviation | Full Form |
|--------------|-----------|
| DS | DeepSpeed |
| ZeRO | Zero Redundancy Optimizer |
| DP | Data Parallelism |
| TP | Tensor Parallelism |
| PP | Pipeline Parallelism |
| SP | Sequence Parallelism |
| GAS | Gradient Accumulation Steps |
| MoE | Mixture of Experts |
| KV | Key-Value (cache) |
| RLHF | Reinforcement Learning from Human Feedback |
| FP16/BF16 | Half-precision floating point |
| NCCL | NVIDIA Collective Communications Library |
| CCL | Intel oneCCL |

---

*Generated from commit `4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`*
