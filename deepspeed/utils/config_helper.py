# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

"""Configuration helper for suggesting optimal DeepSpeed configurations.

This module provides utilities to help users generate optimal DeepSpeed
configurations based on their hardware and model specifications.

Example:
    >>> from deepspeed.utils.config_helper import suggest_config
    >>> config = suggest_config(
    ...     model_params=7_000_000_000,  # 7B parameters
    ...     num_gpus=8,
    ...     gpu_memory_gb=80
    ... )
    >>> print(config)
"""

from typing import Dict, Any, Optional


def estimate_memory_per_gpu(
    model_params: int,
    num_gpus: int,
    zero_stage: int = 0,
    mixed_precision: bool = True,
    optimizer_states: int = 2  # Adam has 2 states (momentum, variance)
) -> float:
    """Estimate memory usage per GPU for a given configuration.

    This provides a rough estimate of memory usage. Actual usage may vary
    based on model architecture, batch size, and activation memory.

    Args:
        model_params: Total number of model parameters.
        num_gpus: Number of GPUs for distributed training.
        zero_stage: ZeRO optimization stage (0, 1, 2, or 3).
        mixed_precision: Whether using FP16/BF16 mixed precision.
        optimizer_states: Number of optimizer states (2 for Adam).

    Returns:
        Estimated memory usage per GPU in GB.
    """
    # Bytes per parameter
    param_bytes = 2 if mixed_precision else 4  # FP16/BF16 or FP32

    # Gradient bytes (same as param)
    grad_bytes = param_bytes

    # Optimizer state bytes (always FP32)
    opt_state_bytes = 4 * optimizer_states

    # Master weights for mixed precision
    master_weight_bytes = 4 if mixed_precision else 0

    # Total bytes per parameter
    total_per_param = param_bytes + grad_bytes + opt_state_bytes + master_weight_bytes

    # Apply ZeRO partitioning
    if zero_stage == 0:
        # No partitioning - each GPU has everything
        memory_bytes = model_params * total_per_param
    elif zero_stage == 1:
        # Optimizer states partitioned
        partitioned = opt_state_bytes + master_weight_bytes
        replicated = param_bytes + grad_bytes
        memory_bytes = model_params * (replicated + partitioned / num_gpus)
    elif zero_stage == 2:
        # Optimizer states + gradients partitioned
        partitioned = opt_state_bytes + master_weight_bytes + grad_bytes
        replicated = param_bytes
        memory_bytes = model_params * (replicated + partitioned / num_gpus)
    else:  # zero_stage == 3
        # Everything partitioned
        memory_bytes = model_params * total_per_param / num_gpus

    # Convert to GB
    return memory_bytes / (1024 ** 3)


def suggest_config(
    model_params: int,
    num_gpus: int,
    gpu_memory_gb: float,
    batch_size: Optional[int] = None,
    sequence_length: Optional[int] = None,
    use_offload: bool = False
) -> Dict[str, Any]:
    """Suggest optimal DeepSpeed configuration based on hardware and model.

    This function analyzes your hardware constraints and model size to
    recommend an appropriate ZeRO stage and related optimizations.

    Args:
        model_params: Total number of model parameters.
        num_gpus: Number of GPUs available for training.
        gpu_memory_gb: Memory per GPU in GB.
        batch_size: Target batch size (optional).
        sequence_length: Sequence length for transformer models (optional).
        use_offload: Whether to consider CPU/NVMe offloading.

    Returns:
        Dictionary with suggested configuration and explanation.

    Example:
        >>> config = suggest_config(
        ...     model_params=7_000_000_000,
        ...     num_gpus=8,
        ...     gpu_memory_gb=80
        ... )
        >>> print(config['_suggestion'])
    """
    # Estimate memory for each stage
    stage_memories = {}
    for stage in [0, 1, 2, 3]:
        stage_memories[stage] = estimate_memory_per_gpu(model_params, num_gpus, stage)

    # Leave some headroom for activations and framework overhead
    available_memory = gpu_memory_gb * 0.7  # Use 70% of GPU memory

    # Determine optimal stage
    if stage_memories[0] < available_memory:
        stage = 0
        suggestion = "Model fits easily without ZeRO. Stage 0 (data parallelism) recommended for fastest training."
    elif stage_memories[1] < available_memory:
        stage = 1
        suggestion = (
            "Model fits with optimizer state partitioning. "
            "Stage 1 minimizes communication overhead while reducing memory."
        )
    elif stage_memories[2] < available_memory:
        stage = 2
        suggestion = (
            "Model fits with gradient + optimizer state partitioning. "
            "Stage 2 provides good balance of memory savings and performance."
        )
    elif stage_memories[3] < available_memory:
        stage = 3
        suggestion = (
            "Model requires parameter partitioning. "
            "Stage 3 enables training but has higher communication overhead."
        )
    else:
        stage = 3
        suggestion = (
            "Model is too large for GPU memory even with Stage 3. "
            "Consider using CPU/NVMe offloading or more GPUs."
        )
        use_offload = True

    # Build configuration
    config = {
        "zero_optimization": {
            "stage": stage,
        },
        "_suggestion": suggestion,
        "_memory_estimates": {
            f"stage_{s}": f"{mem:.2f} GB" for s, mem in stage_memories.items()
        },
        "_available_memory": f"{available_memory:.2f} GB (70% of {gpu_memory_gb} GB)"
    }

    # Add stage-specific optimizations
    if stage >= 2:
        config["zero_optimization"]["overlap_comm"] = True
        config["zero_optimization"]["contiguous_gradients"] = True
        config["zero_optimization"]["reduce_scatter"] = True
        config["zero_optimization"]["reduce_bucket_size"] = int(5e8)
        config["zero_optimization"]["allgather_bucket_size"] = int(5e8)

    if stage == 3:
        config["zero_optimization"]["stage3_prefetch_bucket_size"] = int(5e8)
        config["zero_optimization"]["stage3_param_persistence_threshold"] = int(1e6)

    # Add offloading if needed or requested
    if use_offload and stage == 3:
        config["zero_optimization"]["offload_optimizer"] = {
            "device": "cpu",
            "pin_memory": True
        }
        config["zero_optimization"]["offload_param"] = {
            "device": "cpu",
            "pin_memory": True
        }
        config["_suggestion"] += " CPU offloading enabled to fit model in memory."

    # Add precision recommendation
    config["bf16"] = {"enabled": True}
    config["_precision_note"] = (
        "BF16 recommended for modern GPUs (Ampere+). "
        "Use FP16 for older GPUs or set both to false for FP32 training."
    )

    # Add batch size configuration if provided
    if batch_size:
        config["train_batch_size"] = batch_size

    return config


def print_config_suggestion(
    model_params: int,
    num_gpus: int,
    gpu_memory_gb: float,
    **kwargs
) -> None:
    """Print a formatted configuration suggestion.

    Args:
        model_params: Total number of model parameters.
        num_gpus: Number of GPUs available.
        gpu_memory_gb: Memory per GPU in GB.
        **kwargs: Additional arguments passed to suggest_config.
    """
    import json

    config = suggest_config(model_params, num_gpus, gpu_memory_gb, **kwargs)

    print("\n" + "=" * 60)
    print("DeepSpeed Configuration Suggestion")
    print("=" * 60)

    # Print summary
    print(f"\nModel Parameters: {model_params:,}")
    print(f"GPUs: {num_gpus}")
    print(f"GPU Memory: {gpu_memory_gb} GB")

    # Print memory estimates
    print("\nMemory Estimates per GPU:")
    for stage, mem in config.get("_memory_estimates", {}).items():
        print(f"  {stage}: {mem}")
    print(f"  Available: {config.get('_available_memory', 'N/A')}")

    # Print suggestion
    print(f"\nSuggestion: {config['_suggestion']}")

    # Print precision note
    if "_precision_note" in config:
        print(f"\nPrecision: {config['_precision_note']}")

    # Print configuration (without internal fields)
    clean_config = {k: v for k, v in config.items() if not k.startswith("_")}
    print("\nSuggested Configuration:")
    print(json.dumps(clean_config, indent=2))
    print("\n" + "=" * 60 + "\n")
