# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

"""Configuration linter for catching issues before training.

This module provides a ConfigLinter class that analyzes DeepSpeed configuration
dictionaries to identify deprecated parameters, conflicting settings, and
suboptimal configurations.

Example:
    >>> from deepspeed.utils.config_linter import ConfigLinter
    >>> config = {"zero_optimization": {"stage": 3}}
    >>> linter = ConfigLinter(config)
    >>> errors, warnings = linter.lint()
    >>> for warning in warnings:
    ...     print(f"Warning: {warning}")
"""

from typing import Any, Dict, List, Tuple, Optional


class ConfigLinter:
    """Linter for DeepSpeed configuration dictionaries.

    Checks for deprecated parameters, conflicting settings, and suboptimal
    configurations that may cause issues during training.

    Attributes:
        config: The configuration dictionary to lint.
        warnings: List of warning messages found during linting.
        errors: List of error messages found during linting.
    """

    def __init__(self, config: Dict[str, Any]):
        """Initialize the ConfigLinter.

        Args:
            config: DeepSpeed configuration dictionary to lint.
        """
        self.config = config
        self.warnings: List[str] = []
        self.errors: List[str] = []

    def lint(self) -> Tuple[List[str], List[str]]:
        """Perform all linting checks on the configuration.

        Returns:
            A tuple of (errors, warnings) where each is a list of message strings.
        """
        self._check_deprecated_params()
        self._check_conflicting_params()
        self._check_suboptimal_settings()
        self._check_common_mistakes()
        return self.errors, self.warnings

    def _get_nested(self, param: str) -> Optional[Any]:
        """Get a nested parameter value using dot notation.

        Args:
            param: Parameter path like "zero_optimization.stage".

        Returns:
            The parameter value or None if not found.
        """
        keys = param.split(".")
        value = self.config
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return None
        return value

    def _check_deprecated_params(self):
        """Check for deprecated parameters and suggest replacements."""
        deprecated = {
            "fp16.hysteresis": "Consider using loss_scale_window for dynamic loss scaling control",
            "zero_optimization.cpu_offload": "Use zero_optimization.offload_optimizer instead",
            "zero_optimization.cpu_offload_param": "Use zero_optimization.offload_param instead",
            "zero_optimization.cpu_offload_use_pin_memory": "Use zero_optimization.offload_param.pin_memory instead",
            "zero_optimization.allgather_partitions": "This parameter has been removed",
            "csv_monitor": "Use tensorboard or wandb monitoring instead",
        }
        for param, message in deprecated.items():
            if self._get_nested(param) is not None:
                self.warnings.append(f"Deprecated parameter '{param}': {message}")

    def _check_conflicting_params(self):
        """Check for conflicting parameter combinations."""
        # FP16 and BF16 conflict
        fp16_enabled = self._get_nested("fp16.enabled")
        bf16_enabled = self._get_nested("bf16.enabled")
        if fp16_enabled and bf16_enabled:
            self.errors.append(
                "Conflict: Both fp16.enabled and bf16.enabled are true. "
                "Choose one precision mode. BF16 is recommended for transformers on Ampere+ GPUs."
            )

        # AMP and FP16/BF16 conflict
        amp_enabled = self._get_nested("amp.enabled")
        if amp_enabled and (fp16_enabled or bf16_enabled):
            self.warnings.append(
                "AMP is enabled along with FP16/BF16. "
                "This is typically redundant - consider using only one precision configuration."
            )

        # ZeRO Stage 3 specific conflicts
        zero_stage = self._get_nested("zero_optimization.stage")
        if zero_stage == 3:
            # Check for incompatible gradient accumulation settings
            grad_acc = self._get_nested("gradient_accumulation_steps")
            reduce_scatter = self._get_nested("zero_optimization.reduce_scatter")
            if grad_acc and grad_acc > 1 and reduce_scatter is False:
                self.warnings.append(
                    "ZeRO Stage 3 with gradient_accumulation > 1 should use reduce_scatter=true "
                    "for better memory efficiency."
                )

    def _check_suboptimal_settings(self):
        """Check for suboptimal settings that may affect performance."""
        zero_stage = self._get_nested("zero_optimization.stage")

        # ZeRO-3 without overlap_comm
        if zero_stage == 3:
            overlap_comm = self._get_nested("zero_optimization.overlap_comm")
            if overlap_comm is False:
                self.warnings.append(
                    "ZeRO-3 without overlap_comm may be slow. "
                    "Consider: zero_optimization.overlap_comm = true"
                )

            # ZeRO-3 without contiguous gradients
            contiguous_gradients = self._get_nested("zero_optimization.contiguous_gradients")
            if contiguous_gradients is False:
                self.warnings.append(
                    "ZeRO-3 with contiguous_gradients=false may have memory fragmentation. "
                    "Consider: zero_optimization.contiguous_gradients = true"
                )

        # ZeRO-2 without reduce_scatter
        if zero_stage == 2:
            reduce_scatter = self._get_nested("zero_optimization.reduce_scatter")
            if reduce_scatter is False:
                self.warnings.append(
                    "ZeRO-2 without reduce_scatter uses allreduce which is less efficient. "
                    "Consider: zero_optimization.reduce_scatter = true"
                )

        # Small bucket sizes
        reduce_bucket = self._get_nested("zero_optimization.reduce_bucket_size")
        if reduce_bucket and reduce_bucket < 1e7:
            self.warnings.append(
                f"reduce_bucket_size={reduce_bucket} is quite small and may cause performance issues. "
                "Consider using 5e8 (500M) or larger for better performance."
            )

        allgather_bucket = self._get_nested("zero_optimization.allgather_bucket_size")
        if allgather_bucket and allgather_bucket < 1e7:
            self.warnings.append(
                f"allgather_bucket_size={allgather_bucket} is quite small and may cause performance issues. "
                "Consider using 5e8 (500M) or larger for better performance."
            )

        # FP16 master weights without ZeRO-2
        fp16_master_weights = self._get_nested("fp16.fp16_master_weights_and_grads")
        if fp16_master_weights and zero_stage != 2:
            self.errors.append(
                "fp16.fp16_master_weights_and_grads is only supported with ZeRO Stage 2."
            )

        # Dynamic loss scaling warnings
        loss_scale = self._get_nested("fp16.loss_scale")
        if loss_scale and loss_scale > 0:
            self.warnings.append(
                f"Using static loss_scale={loss_scale}. "
                "Consider using dynamic loss scaling (loss_scale=0) for better stability."
            )

    def _check_common_mistakes(self):
        """Check for common configuration mistakes."""
        # Missing batch size configuration
        train_batch = self._get_nested("train_batch_size")
        micro_batch = self._get_nested("train_micro_batch_size_per_gpu")
        if train_batch is None and micro_batch is None:
            self.errors.append(
                "Missing batch size configuration. "
                "Set either train_batch_size or train_micro_batch_size_per_gpu."
            )

        # Scheduler without optimizer
        scheduler = self._get_nested("scheduler")
        optimizer = self._get_nested("optimizer")
        if scheduler and not optimizer:
            self.warnings.append(
                "Scheduler is configured but no optimizer is specified. "
                "The scheduler may not work as expected."
            )

        # ZeRO without optimizer
        zero_stage = self._get_nested("zero_optimization.stage")
        if zero_stage and zero_stage > 0 and not optimizer:
            self.warnings.append(
                "ZeRO optimization is enabled but no DeepSpeed optimizer is configured. "
                "Make sure to pass your optimizer to deepspeed.initialize() or configure it in the config."
            )

        # Gradient clipping sanity check
        gradient_clipping = self._get_nested("gradient_clipping")
        if gradient_clipping is not None and gradient_clipping <= 0:
            self.warnings.append(
                f"gradient_clipping={gradient_clipping} will effectively disable gradient clipping. "
                "Use a positive value like 1.0 or remove the parameter to disable."
            )


def lint_config(config: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """Convenience function to lint a configuration dictionary.

    Args:
        config: DeepSpeed configuration dictionary to lint.

    Returns:
        A tuple of (errors, warnings) where each is a list of message strings.

    Example:
        >>> config = {"zero_optimization": {"stage": 3, "overlap_comm": false}}
        >>> errors, warnings = lint_config(config)
    """
    linter = ConfigLinter(config)
    return linter.lint()
