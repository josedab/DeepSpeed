# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

"""Command-line interface for DeepSpeed configuration linter.

This script provides a CLI for linting DeepSpeed configuration files to
identify deprecated parameters, conflicting settings, and suboptimal
configurations before training.

Usage:
    python -m deepspeed.utils.config_lint_cli ds_config.json

    # Or with the installed command
    ds-config-lint ds_config.json
"""

import argparse
import json
import sys
import os

try:
    import hjson
    HAS_HJSON = True
except ImportError:
    HAS_HJSON = False

from .config_linter import ConfigLinter


def load_config(config_path: str) -> dict:
    """Load configuration from a JSON or HJSON file.

    Args:
        config_path: Path to the configuration file.

    Returns:
        Loaded configuration dictionary.

    Raises:
        FileNotFoundError: If the config file doesn't exist.
        json.JSONDecodeError: If the file is not valid JSON/HJSON.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, 'r') as f:
        content = f.read()

    # Try HJSON first (if available), then JSON
    if HAS_HJSON:
        try:
            return hjson.loads(content)
        except Exception:
            pass

    return json.loads(content)


def main():
    """Main entry point for the config linter CLI."""
    parser = argparse.ArgumentParser(
        description="Lint DeepSpeed configuration files for issues and optimizations.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  ds-config-lint ds_config.json
  ds-config-lint --verbose ds_config.json
  ds-config-lint --json ds_config.json

Exit codes:
  0: No errors found
  1: Errors found in configuration
  2: File not found or invalid JSON
"""
    )

    parser.add_argument(
        "config",
        type=str,
        help="Path to DeepSpeed configuration JSON file"
    )

    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Show detailed output including all checks performed"
    )

    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results in JSON format"
    )

    parser.add_argument(
        "--warnings-as-errors",
        action="store_true",
        help="Treat warnings as errors (affects exit code)"
    )

    args = parser.parse_args()

    # Load configuration
    try:
        config = load_config(args.config)
    except FileNotFoundError as e:
        if args.json:
            print(json.dumps({"error": str(e)}))
        else:
            print(f"Error: {e}", file=sys.stderr)
        sys.exit(2)
    except json.JSONDecodeError as e:
        if args.json:
            print(json.dumps({"error": f"Invalid JSON: {e}"}))
        else:
            print(f"Error: Invalid JSON in {args.config}: {e}", file=sys.stderr)
        sys.exit(2)

    # Run linter
    linter = ConfigLinter(config)
    errors, warnings = linter.lint()

    # Output results
    if args.json:
        result = {
            "config_file": args.config,
            "errors": errors,
            "warnings": warnings,
            "error_count": len(errors),
            "warning_count": len(warnings)
        }
        print(json.dumps(result, indent=2))
    else:
        print(f"\nDeepSpeed Configuration Lint: {args.config}")
        print("=" * 60)

        if errors:
            print(f"\nErrors ({len(errors)}):")
            for i, error in enumerate(errors, 1):
                print(f"  {i}. {error}")

        if warnings:
            print(f"\nWarnings ({len(warnings)}):")
            for i, warning in enumerate(warnings, 1):
                print(f"  {i}. {warning}")

        if not errors and not warnings:
            print("\nNo issues found!")
        else:
            print(f"\nSummary: {len(errors)} error(s), {len(warnings)} warning(s)")

        print("=" * 60 + "\n")

    # Determine exit code
    if errors:
        sys.exit(1)
    elif warnings and args.warnings_as_errors:
        sys.exit(1)
    else:
        sys.exit(0)


if __name__ == "__main__":
    main()
