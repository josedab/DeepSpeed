# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""
Tests for the performance regression benchmark suite.
"""

import json
import os
import sys
import tempfile
import pytest

import torch

# Add benchmarks directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'benchmarks'))

from benchmark_suite import (
    BenchmarkResult,
    BenchmarkModel,
    create_benchmark_config,
    BENCHMARK_CASES,
)
from compare import (
    compare_results,
    RegressionReport,
    calculate_change,
    format_report,
    generate_github_summary,
)


class TestBenchmarkResult:
    """Tests for BenchmarkResult dataclass."""

    def test_default_values(self):
        result = BenchmarkResult()
        assert result.throughput == 0.0
        assert result.memory_peak == 0.0
        assert result.step_time == 0.0
        assert result.success is True
        assert result.error is None

    def test_to_dict(self):
        result = BenchmarkResult(
            throughput=100.0,
            memory_peak=2.5,
            step_time=10.0,
            success=True
        )
        d = result.to_dict()
        assert d['throughput'] == 100.0
        assert d['memory_peak'] == 2.5
        assert d['step_time'] == 10.0
        assert d['success'] is True


class TestBenchmarkModel:
    """Tests for BenchmarkModel."""

    def test_model_creation(self):
        model = BenchmarkModel(hidden_dim=64, nlayers=2)
        assert len(model.linears) == 2
        assert model.hidden_dim == 64

    def test_model_forward(self):
        model = BenchmarkModel(hidden_dim=64, nlayers=2)
        x = torch.randn(4, 64)
        y = torch.randint(0, 64, (4,))
        loss = model(x, y)
        assert loss.dim() == 0  # scalar
        assert loss.item() > 0

    def test_model_with_activation_checkpointing(self):
        model = BenchmarkModel(
            hidden_dim=64,
            nlayers=2,
            activation_checkpointing=True
        )
        model.train()
        x = torch.randn(4, 64)
        y = torch.randint(0, 64, (4,))
        loss = model(x, y)
        assert loss.item() > 0


class TestBenchmarkConfig:
    """Tests for configuration creation."""

    def test_basic_config(self):
        config = create_benchmark_config(stage=1)
        assert config['zero_optimization']['stage'] == 1
        assert 'optimizer' in config
        assert config['train_batch_size'] == 32

    def test_fp16_config(self):
        config = create_benchmark_config(stage=1, fp16=True)
        assert 'fp16' in config
        assert config['fp16']['enabled'] is True
        assert 'bf16' not in config

    def test_bf16_config(self):
        config = create_benchmark_config(stage=1, bf16=True)
        assert 'bf16' in config
        assert config['bf16']['enabled'] is True
        assert 'fp16' not in config

    def test_zero3_config(self):
        config = create_benchmark_config(stage=3)
        assert config['zero_optimization']['stage'] == 3
        assert 'stage3_prefetch_bucket_size' in config['zero_optimization']

    def test_gradient_accumulation_config(self):
        config = create_benchmark_config(
            stage=1,
            gradient_accumulation_steps=4
        )
        assert config['gradient_accumulation_steps'] == 4


class TestBenchmarkCases:
    """Tests for benchmark case definitions."""

    def test_all_cases_have_name(self):
        for case in BENCHMARK_CASES:
            assert 'name' in case
            assert len(case['name']) > 0

    def test_all_cases_have_required_fields(self):
        for case in BENCHMARK_CASES:
            # Each case should have at least name and either stage or a feature flag
            assert 'name' in case
            has_config = any([
                'stage' in case,
                'fp16' in case,
                'bf16' in case,
                'activation_checkpointing' in case,
                'gradient_accumulation_steps' in case,
            ])
            assert has_config, f"Case {case['name']} missing configuration"

    def test_unique_names(self):
        names = [case['name'] for case in BENCHMARK_CASES]
        assert len(names) == len(set(names)), "Duplicate benchmark names found"


class TestCompareResults:
    """Tests for the comparison script."""

    def test_calculate_change(self):
        assert calculate_change(100, 110) == 10.0
        assert calculate_change(100, 90) == -10.0
        assert calculate_change(100, 100) == 0.0
        assert calculate_change(0, 100) == 0.0  # Handle zero baseline

    def test_no_regressions(self):
        baseline = {
            'test1': {'throughput': 100, 'memory_peak': 2.0, 'step_time': 10, 'success': True}
        }
        current = {
            'test1': {'throughput': 100, 'memory_peak': 2.0, 'step_time': 10, 'success': True}
        }
        report = compare_results(baseline, current, threshold_pct=5)
        assert not report.has_regressions

    def test_throughput_regression(self):
        baseline = {
            'test1': {'throughput': 100, 'memory_peak': 2.0, 'step_time': 10, 'success': True}
        }
        current = {
            'test1': {'throughput': 90, 'memory_peak': 2.0, 'step_time': 10, 'success': True}
        }
        report = compare_results(baseline, current, throughput_threshold=5)
        assert report.has_regressions
        assert len(report.regressions) == 1
        assert report.regressions[0]['metric'] == 'throughput'

    def test_memory_regression(self):
        baseline = {
            'test1': {'throughput': 100, 'memory_peak': 2.0, 'step_time': 10, 'success': True}
        }
        current = {
            'test1': {'throughput': 100, 'memory_peak': 2.5, 'step_time': 10, 'success': True}
        }
        report = compare_results(baseline, current, memory_threshold=5)
        assert report.has_regressions
        assert any(r['metric'] == 'memory' for r in report.regressions)

    def test_step_time_regression(self):
        baseline = {
            'test1': {'throughput': 100, 'memory_peak': 2.0, 'step_time': 10, 'success': True}
        }
        current = {
            'test1': {'throughput': 100, 'memory_peak': 2.0, 'step_time': 15, 'success': True}
        }
        report = compare_results(baseline, current, step_time_threshold=5)
        assert report.has_regressions
        assert any(r['metric'] == 'step_time' for r in report.regressions)

    def test_improvement_detection(self):
        baseline = {
            'test1': {'throughput': 100, 'memory_peak': 2.0, 'step_time': 10, 'success': True}
        }
        current = {
            'test1': {'throughput': 120, 'memory_peak': 1.5, 'step_time': 8, 'success': True}
        }
        report = compare_results(baseline, current, throughput_threshold=5,
                                  memory_threshold=5, step_time_threshold=5)
        assert not report.has_regressions
        assert len(report.improvements) > 0

    def test_missing_test(self):
        baseline = {
            'test1': {'throughput': 100, 'memory_peak': 2.0, 'step_time': 10, 'success': True}
        }
        current = {}
        report = compare_results(baseline, current)
        assert len(report.skipped) == 1

    def test_failed_test(self):
        baseline = {
            'test1': {'throughput': 100, 'memory_peak': 2.0, 'step_time': 10, 'success': True}
        }
        current = {
            'test1': {'success': False, 'error': 'Test failed'}
        }
        report = compare_results(baseline, current)
        assert len(report.failed) == 1


class TestReportGeneration:
    """Tests for report generation."""

    def test_format_report_no_regressions(self):
        report = RegressionReport()
        report.unchanged = ['test1']
        output = format_report(report)
        assert 'No regressions detected' in output
        assert 'SUMMARY' in output

    def test_format_report_with_regressions(self):
        report = RegressionReport()
        report.regressions = [{
            'test': 'test1',
            'metric': 'throughput',
            'baseline': 100,
            'current': 90,
            'change': '-10.0%',
            'unit': 'samples/sec'
        }]
        output = format_report(report)
        assert 'REGRESSIONS DETECTED' in output
        assert 'test1' in output

    def test_github_summary_no_regressions(self):
        report = RegressionReport()
        summary = generate_github_summary(report)
        assert ':white_check_mark:' in summary

    def test_github_summary_with_regressions(self):
        report = RegressionReport()
        report.regressions = [{
            'test': 'test1',
            'metric': 'throughput',
            'baseline': 100,
            'current': 90,
            'change': '-10.0%',
            'unit': 'samples/sec'
        }]
        summary = generate_github_summary(report)
        assert ':warning:' in summary
        assert 'test1' in summary


class TestFileOperations:
    """Tests for file I/O operations."""

    def test_save_and_load_results(self):
        from benchmark_suite import save_results, load_results

        results = {
            'test1': {
                'throughput': 100.5,
                'memory_peak': 2.5,
                'step_time': 10.0,
                'success': True
            }
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, 'results.json')
            save_results(results, filepath)

            loaded = load_results(filepath)
            assert loaded == results

    def test_compare_from_files(self):
        from compare import load_results

        baseline = {'test1': {'throughput': 100, 'memory_peak': 2.0, 'step_time': 10, 'success': True}}
        current = {'test1': {'throughput': 90, 'memory_peak': 2.0, 'step_time': 10, 'success': True}}

        with tempfile.TemporaryDirectory() as tmpdir:
            baseline_path = os.path.join(tmpdir, 'baseline.json')
            current_path = os.path.join(tmpdir, 'current.json')

            with open(baseline_path, 'w') as f:
                json.dump(baseline, f)
            with open(current_path, 'w') as f:
                json.dump(current, f)

            loaded_baseline = load_results(baseline_path)
            loaded_current = load_results(current_path)

            report = compare_results(loaded_baseline, loaded_current, throughput_threshold=5)
            assert report.has_regressions


# Helper function for compare.py compatibility
def compare_results(baseline, current, threshold_pct=5, throughput_threshold=None,
                    memory_threshold=None, step_time_threshold=None):
    """Wrapper to match the function signature in compare.py."""
    from compare import compare_results as _compare_results
    return _compare_results(
        baseline, current,
        throughput_threshold=throughput_threshold or threshold_pct,
        memory_threshold=memory_threshold or threshold_pct,
        step_time_threshold=step_time_threshold or threshold_pct
    )
