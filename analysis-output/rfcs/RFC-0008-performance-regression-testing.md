# RFC-0008: Performance Regression Testing

**Status:** Draft
**Author:** Analysis Team
**Created:** 2025-11-18
**Based On:** Commit `4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`

## Summary

Implement automated performance regression testing in CI to detect throughput and memory regressions before they reach production.

## Motivation

DeepSpeed lacks automated performance regression detection:

- No baseline performance metrics tracked
- Regressions discovered by users after release
- No performance comparison in PRs
- Manual benchmarking is sporadic

### Impact

- Silent performance degradation over time
- User trust eroded by surprise regressions
- Hard to identify when regression was introduced

## Detailed Design

### 1. Performance Benchmark Suite

```python
# benchmarks/benchmark_suite.py
import deepspeed
import torch
import time

class BenchmarkResult:
    def __init__(self):
        self.throughput = 0  # samples/sec
        self.memory_peak = 0  # GB
        self.step_time = 0   # ms

def benchmark_zero_stage(stage, model_size='125m', steps=100):
    """Benchmark ZeRO stage performance."""
    model = get_model(model_size)
    config = {'zero_optimization': {'stage': stage}}

    engine, _, _, _ = deepspeed.initialize(
        model=model,
        config=config
    )

    # Warmup
    for _ in range(10):
        run_step(engine)

    # Benchmark
    torch.cuda.reset_peak_memory_stats()
    start = time.time()

    for _ in range(steps):
        run_step(engine)

    elapsed = time.time() - start

    result = BenchmarkResult()
    result.throughput = (steps * batch_size) / elapsed
    result.memory_peak = torch.cuda.max_memory_allocated() / 1e9
    result.step_time = (elapsed / steps) * 1000

    return result
```

### 2. CI Integration

```yaml
# .github/workflows/perf-regression.yml
name: Performance Regression Test
on:
  push:
    branches: [master]
  pull_request:

jobs:
  benchmark:
    runs-on: [self-hosted, nvidia, a6000]
    steps:
      - uses: actions/checkout@v3

      - name: Install DeepSpeed
        run: pip install -e .

      - name: Run benchmarks
        run: |
          python benchmarks/benchmark_suite.py \
            --output results/current.json

      - name: Compare with baseline
        run: |
          python benchmarks/compare.py \
            --baseline results/baseline.json \
            --current results/current.json \
            --threshold 5

      - name: Upload results
        uses: actions/upload-artifact@v3
        with:
          name: benchmark-results
          path: results/
```

### 3. Comparison Script

```python
# benchmarks/compare.py
import json
import sys

def compare(baseline_file, current_file, threshold_pct):
    with open(baseline_file) as f:
        baseline = json.load(f)
    with open(current_file) as f:
        current = json.load(f)

    regressions = []

    for test_name in baseline:
        if test_name not in current:
            continue

        b = baseline[test_name]
        c = current[test_name]

        # Check throughput regression
        throughput_change = (c['throughput'] - b['throughput']) / b['throughput']
        if throughput_change < -threshold_pct/100:
            regressions.append({
                'test': test_name,
                'metric': 'throughput',
                'baseline': b['throughput'],
                'current': c['throughput'],
                'change': f"{throughput_change*100:.1f}%"
            })

        # Check memory regression
        memory_change = (c['memory_peak'] - b['memory_peak']) / b['memory_peak']
        if memory_change > threshold_pct/100:
            regressions.append({
                'test': test_name,
                'metric': 'memory',
                'baseline': b['memory_peak'],
                'current': c['memory_peak'],
                'change': f"+{memory_change*100:.1f}%"
            })

    if regressions:
        print("PERFORMANCE REGRESSIONS DETECTED:")
        for r in regressions:
            print(f"  {r['test']}: {r['metric']} {r['change']}")
        sys.exit(1)

    print("No regressions detected")
```

### 4. Benchmark Cases

```python
BENCHMARK_CASES = [
    # ZeRO stages
    {'name': 'zero1_125m', 'stage': 1, 'model': '125m'},
    {'name': 'zero2_125m', 'stage': 2, 'model': '125m'},
    {'name': 'zero3_125m', 'stage': 3, 'model': '125m'},

    # Precision modes
    {'name': 'fp16_125m', 'fp16': True, 'model': '125m'},
    {'name': 'bf16_125m', 'bf16': True, 'model': '125m'},

    # Features
    {'name': 'activation_ckpt', 'activation_checkpointing': True},
    {'name': 'gradient_ckpt', 'gradient_checkpointing': True},
]
```

## Implementation Plan

| Week | Task |
|------|------|
| 1 | Benchmark suite framework |
| 2 | Core benchmark cases |
| 3 | CI integration |
| 4 | Comparison and reporting |

**Total Effort:** 4 weeks

## Success Criteria

- [ ] All PRs checked for >5% regressions
- [ ] Baseline updated on master merges
- [ ] Coverage of ZeRO stages, precisions, key features
- [ ] Clear regression reports in PR comments

---

*RFC based on analysis of commit `4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`*
