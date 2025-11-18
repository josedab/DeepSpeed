# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""
Performance regression comparison script.

Compares benchmark results against a baseline to detect regressions
in throughput or memory usage.
"""

import argparse
import json
import sys
from typing import Dict, List, Any, Optional


class RegressionReport:
    """Container for regression analysis results."""

    def __init__(self):
        self.regressions: List[Dict[str, Any]] = []
        self.improvements: List[Dict[str, Any]] = []
        self.unchanged: List[str] = []
        self.skipped: List[str] = []
        self.failed: List[str] = []

    @property
    def has_regressions(self) -> bool:
        return len(self.regressions) > 0


def load_results(filepath: str) -> Dict[str, Dict]:
    """Load benchmark results from JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)


def calculate_change(baseline: float, current: float) -> float:
    """Calculate percentage change from baseline to current."""
    if baseline == 0:
        return 0.0
    return ((current - baseline) / baseline) * 100


def compare_results(
    baseline: Dict[str, Dict],
    current: Dict[str, Dict],
    throughput_threshold: float = 5.0,
    memory_threshold: float = 5.0,
    step_time_threshold: float = 5.0
) -> RegressionReport:
    """
    Compare current benchmark results against baseline.

    Args:
        baseline: Baseline benchmark results
        current: Current benchmark results
        throughput_threshold: Percentage threshold for throughput regression
        memory_threshold: Percentage threshold for memory regression
        step_time_threshold: Percentage threshold for step time regression

    Returns:
        RegressionReport with analysis results
    """
    report = RegressionReport()

    for test_name, baseline_result in baseline.items():
        # Skip if test not in current results
        if test_name not in current:
            report.skipped.append(test_name)
            continue

        current_result = current[test_name]

        # Handle failed tests
        if not baseline_result.get('success', True):
            report.failed.append(f"{test_name} (baseline failed)")
            continue
        if not current_result.get('success', True):
            report.failed.append(f"{test_name} (current failed)")
            continue

        has_regression = False
        has_improvement = False

        # Check throughput regression (lower is worse)
        b_throughput = baseline_result.get('throughput', 0)
        c_throughput = current_result.get('throughput', 0)
        if b_throughput > 0:
            throughput_change = calculate_change(b_throughput, c_throughput)
            if throughput_change < -throughput_threshold:
                report.regressions.append({
                    'test': test_name,
                    'metric': 'throughput',
                    'baseline': b_throughput,
                    'current': c_throughput,
                    'change': f"{throughput_change:.1f}%",
                    'unit': 'samples/sec'
                })
                has_regression = True
            elif throughput_change > throughput_threshold:
                report.improvements.append({
                    'test': test_name,
                    'metric': 'throughput',
                    'baseline': b_throughput,
                    'current': c_throughput,
                    'change': f"+{throughput_change:.1f}%",
                    'unit': 'samples/sec'
                })
                has_improvement = True

        # Check memory regression (higher is worse)
        b_memory = baseline_result.get('memory_peak', 0)
        c_memory = current_result.get('memory_peak', 0)
        if b_memory > 0:
            memory_change = calculate_change(b_memory, c_memory)
            if memory_change > memory_threshold:
                report.regressions.append({
                    'test': test_name,
                    'metric': 'memory',
                    'baseline': b_memory,
                    'current': c_memory,
                    'change': f"+{memory_change:.1f}%",
                    'unit': 'GB'
                })
                has_regression = True
            elif memory_change < -memory_threshold:
                report.improvements.append({
                    'test': test_name,
                    'metric': 'memory',
                    'baseline': b_memory,
                    'current': c_memory,
                    'change': f"{memory_change:.1f}%",
                    'unit': 'GB'
                })
                has_improvement = True

        # Check step time regression (higher is worse)
        b_step_time = baseline_result.get('step_time', 0)
        c_step_time = current_result.get('step_time', 0)
        if b_step_time > 0:
            step_time_change = calculate_change(b_step_time, c_step_time)
            if step_time_change > step_time_threshold:
                report.regressions.append({
                    'test': test_name,
                    'metric': 'step_time',
                    'baseline': b_step_time,
                    'current': c_step_time,
                    'change': f"+{step_time_change:.1f}%",
                    'unit': 'ms'
                })
                has_regression = True
            elif step_time_change < -step_time_threshold:
                report.improvements.append({
                    'test': test_name,
                    'metric': 'step_time',
                    'baseline': b_step_time,
                    'current': c_step_time,
                    'change': f"{step_time_change:.1f}%",
                    'unit': 'ms'
                })
                has_improvement = True

        # Track unchanged tests
        if not has_regression and not has_improvement:
            report.unchanged.append(test_name)

    return report


def format_report(report: RegressionReport, verbose: bool = False) -> str:
    """Format regression report for display."""
    lines = []

    # Header
    lines.append("=" * 60)
    lines.append("PERFORMANCE REGRESSION REPORT")
    lines.append("=" * 60)
    lines.append("")

    # Regressions
    if report.regressions:
        lines.append("REGRESSIONS DETECTED:")
        lines.append("-" * 40)
        for r in report.regressions:
            lines.append(f"  [{r['test']}] {r['metric']}: {r['change']}")
            lines.append(f"    Baseline: {r['baseline']:.3f} {r['unit']}")
            lines.append(f"    Current:  {r['current']:.3f} {r['unit']}")
        lines.append("")
    else:
        lines.append("No regressions detected")
        lines.append("")

    # Improvements (if verbose)
    if verbose and report.improvements:
        lines.append("IMPROVEMENTS:")
        lines.append("-" * 40)
        for i in report.improvements:
            lines.append(f"  [{i['test']}] {i['metric']}: {i['change']}")
            lines.append(f"    Baseline: {i['baseline']:.3f} {i['unit']}")
            lines.append(f"    Current:  {i['current']:.3f} {i['unit']}")
        lines.append("")

    # Summary
    lines.append("SUMMARY:")
    lines.append("-" * 40)
    lines.append(f"  Regressions:  {len(report.regressions)}")
    lines.append(f"  Improvements: {len(report.improvements)}")
    lines.append(f"  Unchanged:    {len(report.unchanged)}")
    if report.skipped:
        lines.append(f"  Skipped:      {len(report.skipped)}")
    if report.failed:
        lines.append(f"  Failed:       {len(report.failed)}")

    lines.append("")
    lines.append("=" * 60)

    return "\n".join(lines)


def generate_github_summary(report: RegressionReport) -> str:
    """Generate GitHub-flavored markdown summary for PR comments."""
    lines = []

    if report.regressions:
        lines.append("## :warning: Performance Regressions Detected")
        lines.append("")
        lines.append("| Test | Metric | Baseline | Current | Change |")
        lines.append("|------|--------|----------|---------|--------|")
        for r in report.regressions:
            lines.append(
                f"| {r['test']} | {r['metric']} | "
                f"{r['baseline']:.3f} {r['unit']} | "
                f"{r['current']:.3f} {r['unit']} | "
                f"{r['change']} |"
            )
        lines.append("")
    else:
        lines.append("## :white_check_mark: No Performance Regressions")
        lines.append("")

    if report.improvements:
        lines.append("### Improvements")
        lines.append("")
        lines.append("| Test | Metric | Baseline | Current | Change |")
        lines.append("|------|--------|----------|---------|--------|")
        for i in report.improvements:
            lines.append(
                f"| {i['test']} | {i['metric']} | "
                f"{i['baseline']:.3f} {i['unit']} | "
                f"{i['current']:.3f} {i['unit']} | "
                f"{i['change']} |"
            )
        lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description='Compare benchmark results for regressions')
    parser.add_argument('--baseline', type=str, required=True,
                        help='Path to baseline results JSON')
    parser.add_argument('--current', type=str, required=True,
                        help='Path to current results JSON')
    parser.add_argument('--threshold', type=float, default=5.0,
                        help='Regression threshold percentage (default: 5.0)')
    parser.add_argument('--throughput-threshold', type=float, default=None,
                        help='Throughput regression threshold (overrides --threshold)')
    parser.add_argument('--memory-threshold', type=float, default=None,
                        help='Memory regression threshold (overrides --threshold)')
    parser.add_argument('--step-time-threshold', type=float, default=None,
                        help='Step time regression threshold (overrides --threshold)')
    parser.add_argument('--github-summary', type=str, default=None,
                        help='Output path for GitHub-formatted summary')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Show detailed output including improvements')
    parser.add_argument('--fail-on-regression', action='store_true', default=True,
                        help='Exit with error code on regression (default: True)')
    parser.add_argument('--no-fail', action='store_true',
                        help='Do not exit with error code on regression')

    args = parser.parse_args()

    # Load results
    try:
        baseline = load_results(args.baseline)
    except FileNotFoundError:
        print(f"Error: Baseline file not found: {args.baseline}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON in baseline file: {e}")
        sys.exit(1)

    try:
        current = load_results(args.current)
    except FileNotFoundError:
        print(f"Error: Current results file not found: {args.current}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON in current file: {e}")
        sys.exit(1)

    # Determine thresholds
    throughput_threshold = args.throughput_threshold or args.threshold
    memory_threshold = args.memory_threshold or args.threshold
    step_time_threshold = args.step_time_threshold or args.threshold

    # Compare results
    report = compare_results(
        baseline, current,
        throughput_threshold=throughput_threshold,
        memory_threshold=memory_threshold,
        step_time_threshold=step_time_threshold
    )

    # Print report
    print(format_report(report, verbose=args.verbose))

    # Generate GitHub summary if requested
    if args.github_summary:
        summary = generate_github_summary(report)
        with open(args.github_summary, 'w') as f:
            f.write(summary)
        print(f"GitHub summary written to {args.github_summary}")

    # Exit with appropriate code
    if report.has_regressions and args.fail_on_regression and not args.no_fail:
        sys.exit(1)


if __name__ == '__main__':
    main()
