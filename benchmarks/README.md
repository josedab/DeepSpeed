# DeepSpeed Benchmarks

If you are looking for DeepSpeed benchmarks, please see the following resources:

1. [Communication Benchmarking Suite](https://github.com/deepspeedai/DeepSpeedExamples/tree/master/benchmarks/communication)
2. [Inference Benchmarks](https://github.com/deepspeedai/DeepSpeedExamples/tree/master/benchmarks/inference)

## Performance Regression Testing

This directory contains automated performance regression testing tools for DeepSpeed CI.

### Benchmark Suite

The benchmark suite (`benchmark_suite.py`) runs automated performance tests for:

- **ZeRO Stages**: ZeRO-1, ZeRO-2, ZeRO-3 optimizations
- **Precision Modes**: FP16, BF16 mixed precision
- **Features**: Activation checkpointing, gradient accumulation

#### Running Benchmarks

```bash
# Run all benchmarks
python benchmarks/benchmark_suite.py --output results/current.json

# Run specific benchmarks
python benchmarks/benchmark_suite.py --cases zero1_small fp16_small

# Customize run parameters
python benchmarks/benchmark_suite.py --warmup-steps 10 --benchmark-steps 100
```

### Comparison Script

The comparison script (`compare.py`) detects performance regressions:

```bash
# Compare results against baseline
python benchmarks/compare.py \
    --baseline results/baseline.json \
    --current results/current.json \
    --threshold 5

# Generate GitHub-formatted summary
python benchmarks/compare.py \
    --baseline results/baseline.json \
    --current results/current.json \
    --github-summary results/summary.md
```

### CI Integration

Performance regression tests run automatically in CI via `.github/workflows/perf-regression.yml`:

- **On Pull Requests**: Benchmarks run and compare against baseline
- **On Master Push**: Baseline is updated with new results
- **Manual Trigger**: Can update baseline manually via workflow dispatch

### Metrics Tracked

- **Throughput**: Samples per second (regression = decrease)
- **Memory Peak**: Peak GPU memory in GB (regression = increase)
- **Step Time**: Milliseconds per step (regression = increase)

### Adding New Benchmarks

Add new benchmark cases to `BENCHMARK_CASES` in `benchmark_suite.py`:

```python
BENCHMARK_CASES = [
    # ... existing cases ...
    {'name': 'my_new_test', 'stage': 2, 'hidden_dim': 512, 'nlayers': 8, 'fp16': True},
]
```
