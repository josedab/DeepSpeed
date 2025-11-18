# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

"""Tests for configuration error messages and linting utilities."""

import pytest
import json
import tempfile
import os

from deepspeed.runtime.config_errors import ConfigError, DeepSpeedConfigError
from deepspeed.utils.config_linter import ConfigLinter, lint_config
from deepspeed.utils.config_helper import suggest_config, estimate_memory_per_gpu


class TestConfigError:
    """Tests for the ConfigError class."""

    def test_basic_error(self):
        """Test basic error message formatting."""
        error = ConfigError(
            message="Test error message",
            parameter="test_param",
            actual_value=42
        )
        error_str = str(error)
        assert "Test error message" in error_str
        assert "test_param" in error_str
        assert "42" in error_str

    def test_error_with_valid_values(self):
        """Test error message with valid values."""
        error = ConfigError(
            message="Invalid value",
            parameter="test_param",
            actual_value=5,
            valid_values=[0, 1, 2, 3]
        )
        error_str = str(error)
        assert "0, 1, 2, 3" in error_str

    def test_error_with_suggestion(self):
        """Test error message with suggestion."""
        error = ConfigError(
            message="Configuration error",
            parameter="test_param",
            actual_value="bad",
            suggestion="Use a valid value"
        )
        error_str = str(error)
        assert "Suggestion:" in error_str
        assert "Use a valid value" in error_str

    def test_error_with_docs_link(self):
        """Test error message with documentation link."""
        error = ConfigError(
            message="Configuration error",
            docs_link="https://example.com/docs"
        )
        error_str = str(error)
        assert "Documentation:" in error_str
        assert "https://example.com/docs" in error_str

    def test_error_with_related_params(self):
        """Test error message with related parameters."""
        error = ConfigError(
            message="Configuration error",
            related_params=["param1", "param2", "param3"]
        )
        error_str = str(error)
        assert "Related parameters:" in error_str
        assert "param1" in error_str

    def test_error_with_calculation(self):
        """Test error message with calculation details."""
        calculation = """
        x = y * z
        1 = 2 * 3 (incorrect)
        """
        error = ConfigError(
            message="Calculation error",
            calculation=calculation
        )
        error_str = str(error)
        assert "x = y * z" in error_str

    def test_error_inheritance(self):
        """Test that ConfigError inherits from DeepSpeedConfigError."""
        error = ConfigError(message="Test")
        assert isinstance(error, DeepSpeedConfigError)
        assert isinstance(error, Exception)

    def test_full_error_message(self):
        """Test full error message with all fields."""
        error = ConfigError(
            message="Invalid ZeRO stage",
            parameter="zero_optimization.stage",
            actual_value=5,
            valid_values=[0, 1, 2, 3],
            suggestion="Start with stage 2 for most use cases",
            docs_link="https://deepspeed.ai/docs",
            related_params=["offload_optimizer", "offload_param"],
            calculation="Stage must be 0, 1, 2, or 3"
        )
        error_str = str(error)

        # Check all components are present
        assert "Invalid ZeRO stage" in error_str
        assert "zero_optimization.stage" in error_str
        assert "5" in error_str
        assert "0, 1, 2, 3" in error_str
        assert "Start with stage 2" in error_str
        assert "https://deepspeed.ai/docs" in error_str
        assert "offload_optimizer" in error_str


class TestConfigLinter:
    """Tests for the ConfigLinter class."""

    def test_empty_config(self):
        """Test linting an empty configuration."""
        linter = ConfigLinter({})
        errors, warnings = linter.lint()
        # Should have error about missing batch size
        assert any("batch size" in e.lower() for e in errors)

    def test_deprecated_params(self):
        """Test detection of deprecated parameters."""
        config = {
            "train_micro_batch_size_per_gpu": 8,
            "zero_optimization": {
                "cpu_offload": True  # Deprecated
            }
        }
        linter = ConfigLinter(config)
        errors, warnings = linter.lint()
        assert any("cpu_offload" in w.lower() for w in warnings)

    def test_fp16_bf16_conflict(self):
        """Test detection of FP16/BF16 conflict."""
        config = {
            "train_micro_batch_size_per_gpu": 8,
            "fp16": {"enabled": True},
            "bf16": {"enabled": True}
        }
        linter = ConfigLinter(config)
        errors, warnings = linter.lint()
        assert any("fp16" in e.lower() and "bf16" in e.lower() for e in errors)

    def test_zero3_without_overlap_comm(self):
        """Test warning for ZeRO-3 without overlap_comm."""
        config = {
            "train_micro_batch_size_per_gpu": 8,
            "zero_optimization": {
                "stage": 3,
                "overlap_comm": False
            }
        }
        linter = ConfigLinter(config)
        errors, warnings = linter.lint()
        assert any("overlap_comm" in w.lower() for w in warnings)

    def test_small_bucket_size_warning(self):
        """Test warning for small bucket sizes."""
        config = {
            "train_micro_batch_size_per_gpu": 8,
            "zero_optimization": {
                "stage": 2,
                "reduce_bucket_size": 1000  # Too small
            }
        }
        linter = ConfigLinter(config)
        errors, warnings = linter.lint()
        assert any("reduce_bucket_size" in w.lower() for w in warnings)

    def test_valid_config_no_errors(self):
        """Test that a valid config produces no errors."""
        config = {
            "train_micro_batch_size_per_gpu": 8,
            "gradient_accumulation_steps": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 0.001
                }
            },
            "zero_optimization": {
                "stage": 2,
                "overlap_comm": True
            },
            "bf16": {"enabled": True}
        }
        linter = ConfigLinter(config)
        errors, warnings = linter.lint()
        assert len(errors) == 0

    def test_lint_config_convenience_function(self):
        """Test the lint_config convenience function."""
        config = {
            "train_micro_batch_size_per_gpu": 8
        }
        errors, warnings = lint_config(config)
        assert isinstance(errors, list)
        assert isinstance(warnings, list)

    def test_scheduler_without_optimizer_warning(self):
        """Test warning for scheduler without optimizer."""
        config = {
            "train_micro_batch_size_per_gpu": 8,
            "scheduler": {
                "type": "WarmupLR"
            }
        }
        linter = ConfigLinter(config)
        errors, warnings = linter.lint()
        assert any("scheduler" in w.lower() and "optimizer" in w.lower() for w in warnings)

    def test_fp16_master_weights_without_zero2(self):
        """Test error for fp16_master_weights without ZeRO-2."""
        config = {
            "train_micro_batch_size_per_gpu": 8,
            "fp16": {
                "enabled": True,
                "fp16_master_weights_and_grads": True
            },
            "zero_optimization": {
                "stage": 1
            }
        }
        linter = ConfigLinter(config)
        errors, warnings = linter.lint()
        assert any("fp16_master_weights" in e.lower() for e in errors)


class TestConfigHelper:
    """Tests for the config helper utilities."""

    def test_estimate_memory_stage0(self):
        """Test memory estimation for stage 0."""
        memory = estimate_memory_per_gpu(
            model_params=1_000_000_000,  # 1B params
            num_gpus=8,
            zero_stage=0
        )
        # Should be same for all GPUs (no partitioning)
        assert memory > 0

    def test_estimate_memory_stage3(self):
        """Test memory estimation for stage 3."""
        memory_stage0 = estimate_memory_per_gpu(
            model_params=1_000_000_000,
            num_gpus=8,
            zero_stage=0
        )
        memory_stage3 = estimate_memory_per_gpu(
            model_params=1_000_000_000,
            num_gpus=8,
            zero_stage=3
        )
        # Stage 3 should use much less memory per GPU
        assert memory_stage3 < memory_stage0

    def test_suggest_config_small_model(self):
        """Test config suggestion for a small model."""
        config = suggest_config(
            model_params=100_000_000,  # 100M params
            num_gpus=4,
            gpu_memory_gb=16
        )
        assert "zero_optimization" in config
        # Small model should use lower ZeRO stage
        assert config["zero_optimization"]["stage"] in [0, 1, 2]

    def test_suggest_config_large_model(self):
        """Test config suggestion for a large model."""
        config = suggest_config(
            model_params=70_000_000_000,  # 70B params
            num_gpus=8,
            gpu_memory_gb=80
        )
        assert config["zero_optimization"]["stage"] == 3

    def test_suggest_config_includes_suggestion(self):
        """Test that config suggestion includes explanation."""
        config = suggest_config(
            model_params=1_000_000_000,
            num_gpus=4,
            gpu_memory_gb=32
        )
        assert "_suggestion" in config
        assert isinstance(config["_suggestion"], str)
        assert len(config["_suggestion"]) > 0

    def test_suggest_config_memory_estimates(self):
        """Test that config suggestion includes memory estimates."""
        config = suggest_config(
            model_params=1_000_000_000,
            num_gpus=4,
            gpu_memory_gb=32
        )
        assert "_memory_estimates" in config

    def test_suggest_config_with_batch_size(self):
        """Test config suggestion with batch size."""
        config = suggest_config(
            model_params=1_000_000_000,
            num_gpus=4,
            gpu_memory_gb=32,
            batch_size=32
        )
        assert config.get("train_batch_size") == 32


class TestConfigLintCLI:
    """Tests for the config lint CLI."""

    def test_cli_with_valid_config(self):
        """Test CLI with a valid config file."""
        from deepspeed.utils.config_lint_cli import load_config

        config = {
            "train_micro_batch_size_per_gpu": 8,
            "gradient_accumulation_steps": 1
        }

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(config, f)
            f.flush()

            loaded = load_config(f.name)
            assert loaded == config

        os.unlink(f.name)

    def test_cli_with_nonexistent_file(self):
        """Test CLI with nonexistent file."""
        from deepspeed.utils.config_lint_cli import load_config

        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/path/config.json")

    def test_cli_with_invalid_json(self):
        """Test CLI with invalid JSON."""
        from deepspeed.utils.config_lint_cli import load_config

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            f.write("not valid json {")
            f.flush()

            with pytest.raises(json.JSONDecodeError):
                load_config(f.name)

        os.unlink(f.name)
