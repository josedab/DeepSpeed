# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""
DeepSpeed performance regression benchmarking tools.
"""

from .benchmark_suite import (
    BenchmarkResult,
    BenchmarkModel,
    BENCHMARK_CASES,
    benchmark_configuration,
    run_all_benchmarks,
    create_benchmark_config,
    save_results,
    load_results,
)

from .compare import (
    compare_results,
    RegressionReport,
    format_report,
    generate_github_summary,
)

__all__ = [
    'BenchmarkResult',
    'BenchmarkModel',
    'BENCHMARK_CASES',
    'benchmark_configuration',
    'run_all_benchmarks',
    'create_benchmark_config',
    'save_results',
    'load_results',
    'compare_results',
    'RegressionReport',
    'format_report',
    'generate_github_summary',
]
