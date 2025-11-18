# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

"""
Structured (JSON) logging module for DeepSpeed.

This module provides structured logging capabilities to enable better debugging,
monitoring, and log aggregation in distributed training environments.

Example output:
{
  "timestamp": "2024-01-15T10:30:45.123Z",
  "level": "INFO",
  "component": "engine",
  "event": "step_complete",
  "correlation_id": "train-abc123",
  "rank": 0,
  "world_size": 8,
  "data": {
    "global_step": 1000,
    "loss": 2.345,
    "lr": 1e-4,
    "throughput": 3450
  }
}
"""

import json
import logging
import socket
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

from deepspeed.utils.logging import LoggerFactory, logger as ds_logger


class StructuredLogger:
    """Logger that outputs JSON-formatted log entries with correlation IDs.

    This logger provides structured logging capabilities for distributed training,
    including automatic rank and world size information, correlation IDs for
    tracing operations across ranks, and support for custom metadata.

    Args:
        name (str): Name of the logger/component.
        correlation_id (Optional[str]): Correlation ID for tracing. Auto-generated if not provided.
        include_hostname (bool): Whether to include hostname in log entries.

    Example:
        >>> logger = StructuredLogger("deepspeed.engine")
        >>> logger.info("step_complete", global_step=1000, loss=2.345)
    """

    def __init__(
        self,
        name: str,
        correlation_id: Optional[str] = None,
        include_hostname: bool = False,
    ):
        self.name = name
        self.correlation_id = correlation_id or self._generate_id()
        self.include_hostname = include_hostname
        self._logger = logging.getLogger(f"{name}.structured")
        self._default_context: Dict[str, Any] = {}

        # Configure the underlying logger if not already configured
        if not self._logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(message)s"))
            self._logger.addHandler(handler)
            self._logger.propagate = False

    @staticmethod
    def _generate_id() -> str:
        """Generate a unique correlation ID."""
        return f"ds-{uuid.uuid4().hex[:12]}"

    def _get_rank_info(self) -> tuple:
        """Get current rank and world size from distributed context."""
        try:
            from deepspeed import comm as dist
            if dist.is_initialized():
                return dist.get_rank(), dist.get_world_size()
        except Exception:
            pass
        return 0, 1

    def _build_entry(self, level: str, event: str, **data) -> Dict[str, Any]:
        """Build a structured log entry.

        Args:
            level (str): Log level (INFO, WARNING, ERROR, etc.).
            event (str): Event name/identifier.
            **data: Additional data to include in the log entry.

        Returns:
            Dict[str, Any]: The structured log entry.
        """
        rank, world_size = self._get_rank_info()

        # Merge default context with provided data
        merged_data = {**self._default_context, **data}

        entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": level.upper(),
            "component": self.name,
            "event": event,
            "correlation_id": self.correlation_id,
            "rank": rank,
            "world_size": world_size,
            "data": merged_data
        }

        if self.include_hostname:
            entry["hostname"] = socket.gethostname()

        return entry

    def log(self, level: str, event: str, ranks: Optional[List[int]] = None, **data):
        """Log a structured event with metadata.

        Args:
            level (str): Log level (info, warning, error, debug, critical).
            event (str): Event name/identifier.
            ranks (Optional[List[int]]): List of ranks that should log. None means all ranks.
                                         [-1] means all ranks explicitly.
            **data: Additional data to include in the log entry.
        """
        # Check if this rank should log
        if not self._should_log(ranks):
            return

        entry = self._build_entry(level, event, **data)

        log_level = getattr(logging, level.upper(), logging.INFO)
        self._logger.log(log_level, json.dumps(entry, default=str))

    def _should_log(self, ranks: Optional[List[int]] = None) -> bool:
        """Determine if the current rank should log.

        Args:
            ranks (Optional[List[int]]): List of ranks that should log.

        Returns:
            bool: True if current rank should log, False otherwise.
        """
        try:
            from deepspeed import comm as dist
            if not dist.is_initialized():
                return True

            if ranks is None:
                return True

            my_rank = dist.get_rank()
            if ranks and ranks[0] == -1:
                return True

            return my_rank in set(ranks)
        except Exception:
            return True

    def info(self, event: str, ranks: Optional[List[int]] = None, **data):
        """Log an INFO level structured event.

        Args:
            event (str): Event name/identifier.
            ranks (Optional[List[int]]): List of ranks that should log.
            **data: Additional data to include in the log entry.
        """
        self.log("info", event, ranks=ranks, **data)

    def warning(self, event: str, ranks: Optional[List[int]] = None, **data):
        """Log a WARNING level structured event.

        Args:
            event (str): Event name/identifier.
            ranks (Optional[List[int]]): List of ranks that should log.
            **data: Additional data to include in the log entry.
        """
        self.log("warning", event, ranks=ranks, **data)

    def error(self, event: str, ranks: Optional[List[int]] = None, **data):
        """Log an ERROR level structured event.

        Args:
            event (str): Event name/identifier.
            ranks (Optional[List[int]]): List of ranks that should log.
            **data: Additional data to include in the log entry.
        """
        self.log("error", event, ranks=ranks, **data)

    def debug(self, event: str, ranks: Optional[List[int]] = None, **data):
        """Log a DEBUG level structured event.

        Args:
            event (str): Event name/identifier.
            ranks (Optional[List[int]]): List of ranks that should log.
            **data: Additional data to include in the log entry.
        """
        self.log("debug", event, ranks=ranks, **data)

    def critical(self, event: str, ranks: Optional[List[int]] = None, **data):
        """Log a CRITICAL level structured event.

        Args:
            event (str): Event name/identifier.
            ranks (Optional[List[int]]): List of ranks that should log.
            **data: Additional data to include in the log entry.
        """
        self.log("critical", event, ranks=ranks, **data)

    def with_context(self, **context) -> 'StructuredLogger':
        """Create a child logger with additional default context.

        This is useful for adding persistent metadata to all subsequent log entries
        without having to pass it every time.

        Args:
            **context: Additional context to add to all log entries from this logger.

        Returns:
            StructuredLogger: A new logger with the additional context.

        Example:
            >>> engine_logger = logger.with_context(engine_type="ZeRO-3")
            >>> engine_logger.info("step_complete", loss=2.345)  # Will include engine_type
        """
        child = StructuredLogger(
            self.name,
            self.correlation_id,
            self.include_hostname
        )
        child._default_context = {**self._default_context, **context}
        child._logger = self._logger
        return child

    def set_level(self, level: Union[str, int]):
        """Set the logging level for this logger.

        Args:
            level (Union[str, int]): Log level as string ('info', 'debug', etc.) or int.
        """
        if isinstance(level, str):
            level = getattr(logging, level.upper(), logging.INFO)
        self._logger.setLevel(level)
        for handler in self._logger.handlers:
            handler.setLevel(level)


class StructuredLoggerAdapter:
    """Adapter to use StructuredLogger with traditional logging interface.

    This adapter allows gradual migration from text-based logging to structured
    logging by providing a familiar API.

    Args:
        structured_logger (StructuredLogger): The underlying structured logger.
        default_event (str): Default event name when not specified.
    """

    def __init__(self, structured_logger: StructuredLogger, default_event: str = "log"):
        self._logger = structured_logger
        self._default_event = default_event

    def info(self, message: str, *args, **kwargs):
        """Log an INFO level message."""
        self._logger.info(self._default_event, message=message % args if args else message, **kwargs)

    def warning(self, message: str, *args, **kwargs):
        """Log a WARNING level message."""
        self._logger.warning(self._default_event, message=message % args if args else message, **kwargs)

    def error(self, message: str, *args, **kwargs):
        """Log an ERROR level message."""
        self._logger.error(self._default_event, message=message % args if args else message, **kwargs)

    def debug(self, message: str, *args, **kwargs):
        """Log a DEBUG level message."""
        self._logger.debug(self._default_event, message=message % args if args else message, **kwargs)


def create_structured_logger(
    name: str,
    correlation_id: Optional[str] = None,
    include_hostname: bool = False,
    level: Union[str, int] = logging.INFO
) -> StructuredLogger:
    """Factory function to create a structured logger.

    Args:
        name (str): Name of the logger/component.
        correlation_id (Optional[str]): Correlation ID for tracing.
        include_hostname (bool): Whether to include hostname in log entries.
        level (Union[str, int]): Log level for the logger.

    Returns:
        StructuredLogger: A configured structured logger instance.
    """
    logger = StructuredLogger(name, correlation_id, include_hostname)
    logger.set_level(level)
    return logger


def log_structured(
    event: str,
    component: str = "deepspeed",
    level: str = "info",
    correlation_id: Optional[str] = None,
    ranks: Optional[List[int]] = None,
    **data
):
    """Convenience function for one-off structured log entries.

    This function is useful for quick structured logging without creating
    a persistent logger instance.

    Args:
        event (str): Event name/identifier.
        component (str): Component name.
        level (str): Log level.
        correlation_id (Optional[str]): Correlation ID for tracing.
        ranks (Optional[List[int]]): List of ranks that should log.
        **data: Additional data to include in the log entry.

    Example:
        >>> log_structured("checkpoint_saved", component="checkpoint",
        ...                global_step=1000, path="/data/ckpt")
    """
    logger = StructuredLogger(component, correlation_id)
    logger.log(level, event, ranks=ranks, **data)


# Global structured logger instance for quick access
_global_structured_logger: Optional[StructuredLogger] = None


def get_global_structured_logger() -> StructuredLogger:
    """Get or create the global structured logger instance.

    Returns:
        StructuredLogger: The global structured logger instance.
    """
    global _global_structured_logger
    if _global_structured_logger is None:
        _global_structured_logger = StructuredLogger("deepspeed")
    return _global_structured_logger


def set_global_structured_logger(logger: StructuredLogger):
    """Set the global structured logger instance.

    Args:
        logger (StructuredLogger): The logger to set as global.
    """
    global _global_structured_logger
    _global_structured_logger = logger
