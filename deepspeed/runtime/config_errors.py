# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

"""Configuration error classes with rich, actionable error messages."""

from typing import Any, List, Optional


class DeepSpeedConfigError(Exception):
    """Base exception for DeepSpeed configuration errors."""
    pass


class ConfigError(DeepSpeedConfigError):
    """Rich configuration error with actionable information.

    Provides structured error messages that show what's wrong, why it matters,
    and how to fix it.

    Attributes:
        message: The main error message.
        parameter: The configuration parameter that caused the error.
        actual_value: The value that was provided.
        valid_values: List of valid values or description of valid range.
        suggestion: Helpful suggestion for fixing the error.
        docs_link: Link to relevant documentation.
        related_params: List of related configuration parameters.
        calculation: Detailed calculation or explanation string.
    """

    def __init__(
        self,
        message: str,
        parameter: str = None,
        actual_value: Any = None,
        valid_values: Optional[List] = None,
        suggestion: str = None,
        docs_link: str = None,
        related_params: List[str] = None,
        calculation: str = None
    ):
        self.message = message
        self.parameter = parameter
        self.actual_value = actual_value
        self.valid_values = valid_values
        self.suggestion = suggestion
        self.docs_link = docs_link
        self.related_params = related_params or []
        self.calculation = calculation
        super().__init__(str(self))

    def __str__(self):
        lines = [
            "",
            f"  {self.message}",
            "",
        ]

        if self.parameter:
            lines.append(f"  Parameter: {self.parameter}")

        if self.actual_value is not None:
            lines.append(f"  Current value: {self.actual_value}")

        if self.valid_values:
            if isinstance(self.valid_values, (list, tuple)):
                valid_str = ', '.join(map(str, self.valid_values))
            else:
                valid_str = str(self.valid_values)
            lines.append(f"  Valid values: {valid_str}")

        if self.calculation:
            lines.append("")
            for calc_line in self.calculation.strip().split('\n'):
                lines.append(f"  {calc_line}")

        if self.suggestion:
            lines.append("")
            lines.append(f"  Suggestion: {self.suggestion}")

        if self.related_params:
            lines.append("")
            lines.append(f"  Related parameters: {', '.join(self.related_params)}")

        if self.docs_link:
            lines.append("")
            lines.append(f"  Documentation: {self.docs_link}")

        lines.append("")
        return "\n".join(lines)
