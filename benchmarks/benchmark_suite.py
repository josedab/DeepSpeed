# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""
Performance regression benchmark suite for DeepSpeed.

This module provides automated performance benchmarking for ZeRO stages,
precision modes, and key DeepSpeed features to detect regressions.
"""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Any

import torch
import deepspeed
from deepspeed.accelerator import get_accelerator


@dataclass
class BenchmarkResult:
    """Container for benchmark metrics."""
    throughput: float = 0.0  # samples/sec
    memory_peak: float = 0.0  # GB
    step_time: float = 0.0   # ms
    warmup_time: float = 0.0  # ms
    total_samples: int = 0
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# Benchmark configurations
BENCHMARK_CASES = [
    # ZeRO stages
    {'name': 'zero1_small', 'stage': 1, 'hidden_dim': 256, 'nlayers': 4},
    {'name': 'zero2_small', 'stage': 2, 'hidden_dim': 256, 'nlayers': 4},
    {'name': 'zero3_small', 'stage': 3, 'hidden_dim': 256, 'nlayers': 4},

    # Precision modes
    {'name': 'fp16_small', 'fp16': True, 'stage': 1, 'hidden_dim': 256, 'nlayers': 4},
    {'name': 'bf16_small', 'bf16': True, 'stage': 1, 'hidden_dim': 256, 'nlayers': 4},

    # Features
    {'name': 'activation_ckpt', 'activation_checkpointing': True, 'stage': 2, 'hidden_dim': 512, 'nlayers': 8},
    {'name': 'gradient_accumulation', 'gradient_accumulation_steps': 4, 'stage': 1, 'hidden_dim': 256, 'nlayers': 4},
]


class BenchmarkModel(torch.nn.Module):
    """Simple model for benchmarking with configurable size."""

    def __init__(self, hidden_dim: int = 256, nlayers: int = 4,
                 activation_checkpointing: bool = False):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.nlayers = nlayers
        self.activation_checkpointing = activation_checkpointing

        self.linears = torch.nn.ModuleList([
            torch.nn.Linear(hidden_dim, hidden_dim) for _ in range(nlayers)
        ])
        self.cross_entropy_loss = torch.nn.CrossEntropyLoss()

    def forward(self, x, y):
        for i, linear in enumerate(self.linears):
            if self.activation_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(linear, x, use_reentrant=False)
            else:
                x = linear(x)
            x = torch.nn.functional.relu(x)
        return self.cross_entropy_loss(x, y)


def create_benchmark_config(
    stage: int = 1,
    fp16: bool = False,
    bf16: bool = False,
    gradient_accumulation_steps: int = 1,
    batch_size: int = 32,
    micro_batch_size: int = 8,
    **kwargs
) -> Dict[str, Any]:
    """Create DeepSpeed configuration for benchmarking."""
    config = {
        'train_batch_size': batch_size,
        'train_micro_batch_size_per_gpu': micro_batch_size,
        'gradient_accumulation_steps': gradient_accumulation_steps,
        'optimizer': {
            'type': 'Adam',
            'params': {
                'lr': 1e-4,
                'betas': [0.9, 0.999],
                'eps': 1e-8,
            }
        },
        'zero_optimization': {
            'stage': stage,
        },
        'gradient_clipping': 1.0,
    }

    # Add precision settings
    if fp16:
        config['fp16'] = {
            'enabled': True,
            'loss_scale': 0,
            'initial_scale_power': 16,
        }
    elif bf16:
        config['bf16'] = {
            'enabled': True,
        }

    # Add ZeRO-3 specific settings
    if stage == 3:
        config['zero_optimization'].update({
            'stage3_prefetch_bucket_size': 5e7,
            'stage3_param_persistence_threshold': 1e5,
        })

    return config


def create_dataloader(
    model_engine,
    total_samples: int,
    hidden_dim: int,
    device: torch.device
) -> torch.utils.data.DataLoader:
    """Create synthetic data loader for benchmarking."""
    batch_size = model_engine.train_micro_batch_size_per_gpu()

    # Create synthetic data
    train_data = torch.randn(total_samples, hidden_dim, device=device)
    train_labels = torch.randint(0, hidden_dim, (total_samples,), device=device)

    dataset = torch.utils.data.TensorDataset(train_data, train_labels)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size)


def run_benchmark_step(engine, batch):
    """Run a single benchmark step."""
    x, y = batch
    loss = engine(x, y)
    engine.backward(loss)
    engine.step()
    return loss


def benchmark_configuration(
    name: str,
    stage: int = 1,
    hidden_dim: int = 256,
    nlayers: int = 4,
    fp16: bool = False,
    bf16: bool = False,
    activation_checkpointing: bool = False,
    gradient_accumulation_steps: int = 1,
    batch_size: int = 32,
    micro_batch_size: int = 8,
    warmup_steps: int = 5,
    benchmark_steps: int = 50,
    **kwargs
) -> BenchmarkResult:
    """
    Run benchmark for a specific configuration.

    Args:
        name: Benchmark name
        stage: ZeRO optimization stage
        hidden_dim: Model hidden dimension
        nlayers: Number of model layers
        fp16: Enable FP16 precision
        bf16: Enable BF16 precision
        activation_checkpointing: Enable activation checkpointing
        gradient_accumulation_steps: Number of gradient accumulation steps
        batch_size: Total batch size
        micro_batch_size: Micro batch size per GPU
        warmup_steps: Number of warmup steps
        benchmark_steps: Number of benchmark steps

    Returns:
        BenchmarkResult with performance metrics
    """
    result = BenchmarkResult()

    try:
        # Get accelerator and device
        accelerator = get_accelerator()
        device = accelerator.current_device_name()

        # Create model
        model = BenchmarkModel(
            hidden_dim=hidden_dim,
            nlayers=nlayers,
            activation_checkpointing=activation_checkpointing
        )

        # Create DeepSpeed config
        config = create_benchmark_config(
            stage=stage,
            fp16=fp16,
            bf16=bf16,
            gradient_accumulation_steps=gradient_accumulation_steps,
            batch_size=batch_size,
            micro_batch_size=micro_batch_size,
        )

        # Initialize DeepSpeed engine
        engine, optimizer, _, _ = deepspeed.initialize(
            model=model,
            config=config,
            model_parameters=model.parameters(),
        )

        # Calculate total samples
        total_samples = (warmup_steps + benchmark_steps) * batch_size

        # Create data loader
        dataloader = create_dataloader(
            engine, total_samples, hidden_dim,
            accelerator.current_device()
        )
        data_iter = iter(dataloader)

        # Warmup phase
        warmup_start = time.time()
        for _ in range(warmup_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                batch = next(data_iter)
            run_benchmark_step(engine, batch)

        accelerator.synchronize()
        warmup_time = time.time() - warmup_start

        # Reset memory stats for benchmark
        accelerator.reset_peak_memory_stats()

        # Benchmark phase
        benchmark_start = time.time()
        for _ in range(benchmark_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                batch = next(data_iter)
            run_benchmark_step(engine, batch)

        accelerator.synchronize()
        benchmark_time = time.time() - benchmark_start

        # Calculate metrics
        total_benchmark_samples = benchmark_steps * batch_size

        result.throughput = total_benchmark_samples / benchmark_time
        result.memory_peak = accelerator.max_memory_allocated() / (1024 ** 3)  # GB
        result.step_time = (benchmark_time / benchmark_steps) * 1000  # ms
        result.warmup_time = warmup_time * 1000  # ms
        result.total_samples = total_benchmark_samples
        result.success = True

        # Cleanup
        del engine, optimizer, model
        accelerator.empty_cache()

    except Exception as e:
        result.success = False
        result.error = str(e)

    return result


def run_all_benchmarks(
    cases: Optional[List[Dict]] = None,
    warmup_steps: int = 5,
    benchmark_steps: int = 50,
    verbose: bool = True
) -> Dict[str, Dict]:
    """
    Run all benchmark cases and return results.

    Args:
        cases: List of benchmark configurations (defaults to BENCHMARK_CASES)
        warmup_steps: Number of warmup steps per benchmark
        benchmark_steps: Number of benchmark steps per benchmark
        verbose: Print progress and results

    Returns:
        Dictionary mapping benchmark names to results
    """
    if cases is None:
        cases = BENCHMARK_CASES

    results = {}

    for case in cases:
        name = case['name']

        if verbose:
            print(f"Running benchmark: {name}")

        result = benchmark_configuration(
            **case,
            warmup_steps=warmup_steps,
            benchmark_steps=benchmark_steps
        )

        results[name] = result.to_dict()

        if verbose:
            if result.success:
                print(f"  Throughput: {result.throughput:.2f} samples/sec")
                print(f"  Memory peak: {result.memory_peak:.3f} GB")
                print(f"  Step time: {result.step_time:.2f} ms")
            else:
                print(f"  FAILED: {result.error}")
            print()

    return results


def save_results(results: Dict[str, Dict], output_path: str):
    """Save benchmark results to JSON file."""
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {output_path}")


def load_results(input_path: str) -> Dict[str, Dict]:
    """Load benchmark results from JSON file."""
    with open(input_path, 'r') as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description='DeepSpeed Performance Benchmark Suite')
    parser.add_argument('--output', type=str, default='results/current.json',
                        help='Output path for benchmark results')
    parser.add_argument('--warmup-steps', type=int, default=5,
                        help='Number of warmup steps')
    parser.add_argument('--benchmark-steps', type=int, default=50,
                        help='Number of benchmark steps')
    parser.add_argument('--cases', type=str, nargs='+', default=None,
                        help='Specific benchmark cases to run')
    parser.add_argument('--local_rank', type=int, default=-1,
                        help='Local rank for distributed training')
    parser.add_argument('--quiet', action='store_true',
                        help='Reduce output verbosity')

    args = parser.parse_args()

    # Filter cases if specified
    cases = BENCHMARK_CASES
    if args.cases:
        cases = [c for c in BENCHMARK_CASES if c['name'] in args.cases]
        if not cases:
            print(f"Error: No matching benchmark cases found for {args.cases}")
            print(f"Available cases: {[c['name'] for c in BENCHMARK_CASES]}")
            sys.exit(1)

    # Initialize distributed if needed
    if args.local_rank >= 0:
        deepspeed.init_distributed()

    # Run benchmarks
    results = run_all_benchmarks(
        cases=cases,
        warmup_steps=args.warmup_steps,
        benchmark_steps=args.benchmark_steps,
        verbose=not args.quiet
    )

    # Save results
    save_results(results, args.output)


if __name__ == '__main__':
    main()
