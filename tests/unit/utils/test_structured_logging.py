# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import json
import logging
import pytest
from unittest.mock import patch, MagicMock

from deepspeed.utils.structured_logging import (
    StructuredLogger,
    StructuredLoggerAdapter,
    create_structured_logger,
    log_structured,
    get_global_structured_logger,
    set_global_structured_logger,
)
from deepspeed.utils.config import (
    DeepSpeedStructuredLoggingConfig,
    DeepSpeedStructuredLoggingSamplingConfig,
    get_structured_logging_config,
)


class TestStructuredLogger:
    """Test cases for the StructuredLogger class."""

    def test_logger_creation(self):
        """Test basic logger creation."""
        logger = StructuredLogger("test.component")
        assert logger.name == "test.component"
        assert logger.correlation_id is not None
        assert logger.correlation_id.startswith("ds-")
        assert not logger.include_hostname

    def test_logger_with_custom_correlation_id(self):
        """Test logger creation with custom correlation ID."""
        logger = StructuredLogger("test", correlation_id="custom-123")
        assert logger.correlation_id == "custom-123"

    def test_logger_with_hostname(self):
        """Test logger creation with hostname enabled."""
        logger = StructuredLogger("test", include_hostname=True)
        assert logger.include_hostname is True

    def test_build_entry_structure(self):
        """Test that log entries have the correct structure."""
        logger = StructuredLogger("test.component", correlation_id="test-123")
        entry = logger._build_entry("INFO", "test_event", key1="value1", key2=123)

        assert "timestamp" in entry
        assert entry["level"] == "INFO"
        assert entry["component"] == "test.component"
        assert entry["event"] == "test_event"
        assert entry["correlation_id"] == "test-123"
        assert entry["rank"] == 0  # Default when not distributed
        assert entry["world_size"] == 1  # Default when not distributed
        assert entry["data"]["key1"] == "value1"
        assert entry["data"]["key2"] == 123

    def test_log_levels(self):
        """Test that all log levels work correctly."""
        logger = StructuredLogger("test")

        # Test each log level method exists and doesn't raise
        logger.info("info_event")
        logger.warning("warning_event")
        logger.error("error_event")
        logger.debug("debug_event")
        logger.critical("critical_event")

    def test_with_context(self):
        """Test creating child logger with additional context."""
        parent = StructuredLogger("test", correlation_id="parent-123")
        child = parent.with_context(user_id="user1", session="session1")

        # Child should inherit properties
        assert child.name == parent.name
        assert child.correlation_id == parent.correlation_id

        # Child should have additional context
        entry = child._build_entry("INFO", "test_event")
        assert entry["data"]["user_id"] == "user1"
        assert entry["data"]["session"] == "session1"

    def test_context_merging(self):
        """Test that additional data merges with default context."""
        logger = StructuredLogger("test")
        child = logger.with_context(default_key="default_value")

        entry = child._build_entry("INFO", "test", extra_key="extra_value")
        assert entry["data"]["default_key"] == "default_value"
        assert entry["data"]["extra_key"] == "extra_value"

    def test_set_level(self):
        """Test setting log level."""
        logger = StructuredLogger("test")

        # Test with string
        logger.set_level("DEBUG")
        assert logger._logger.level == logging.DEBUG

        # Test with int
        logger.set_level(logging.WARNING)
        assert logger._logger.level == logging.WARNING

    def test_json_output(self, caplog):
        """Test that log output is valid JSON."""
        logger = StructuredLogger("test", correlation_id="json-test")

        # Capture the log output
        with caplog.at_level(logging.INFO):
            logger.info("test_event", key="value")

        # Find the structured log message
        for record in caplog.records:
            if "test_event" in record.message:
                # Parse as JSON to verify valid format
                entry = json.loads(record.message)
                assert entry["event"] == "test_event"
                assert entry["data"]["key"] == "value"
                break
        else:
            pytest.fail("No structured log entry found")

    @patch('deepspeed.utils.structured_logging.dist')
    def test_rank_filtering_none(self, mock_dist):
        """Test that None ranks logs on all ranks."""
        mock_dist.is_initialized.return_value = True
        mock_dist.get_rank.return_value = 5
        mock_dist.get_world_size.return_value = 8

        logger = StructuredLogger("test")
        assert logger._should_log(None) is True

    @patch('deepspeed.utils.structured_logging.dist')
    def test_rank_filtering_specific(self, mock_dist):
        """Test rank filtering with specific ranks."""
        mock_dist.is_initialized.return_value = True
        mock_dist.get_rank.return_value = 0
        mock_dist.get_world_size.return_value = 8

        logger = StructuredLogger("test")
        assert logger._should_log([0]) is True
        assert logger._should_log([1, 2]) is False

    @patch('deepspeed.utils.structured_logging.dist')
    def test_rank_filtering_all_ranks(self, mock_dist):
        """Test rank filtering with -1 (all ranks)."""
        mock_dist.is_initialized.return_value = True
        mock_dist.get_rank.return_value = 5
        mock_dist.get_world_size.return_value = 8

        logger = StructuredLogger("test")
        assert logger._should_log([-1]) is True

    def test_rank_filtering_not_initialized(self):
        """Test rank filtering when distributed is not initialized."""
        logger = StructuredLogger("test")
        # When not initialized, should always log
        assert logger._should_log([0]) is True
        assert logger._should_log([1, 2, 3]) is True


class TestStructuredLoggerAdapter:
    """Test cases for the StructuredLoggerAdapter class."""

    def test_adapter_creation(self):
        """Test adapter creation."""
        structured = StructuredLogger("test")
        adapter = StructuredLoggerAdapter(structured)
        assert adapter._default_event == "log"

    def test_adapter_with_custom_event(self):
        """Test adapter with custom default event."""
        structured = StructuredLogger("test")
        adapter = StructuredLoggerAdapter(structured, default_event="custom_event")
        assert adapter._default_event == "custom_event"

    def test_adapter_log_methods(self):
        """Test adapter log methods."""
        structured = StructuredLogger("test")
        adapter = StructuredLoggerAdapter(structured)

        # These should not raise
        adapter.info("Test message")
        adapter.warning("Warning message")
        adapter.error("Error message")
        adapter.debug("Debug message")

    def test_adapter_with_formatting(self):
        """Test adapter with string formatting."""
        structured = StructuredLogger("test")
        adapter = StructuredLoggerAdapter(structured)

        # Should support % formatting
        adapter.info("Value: %s", "test")
        adapter.info("Numbers: %d, %d", 1, 2)


class TestFactoryFunctions:
    """Test cases for factory functions."""

    def test_create_structured_logger(self):
        """Test create_structured_logger factory function."""
        logger = create_structured_logger(
            name="factory.test",
            correlation_id="factory-123",
            include_hostname=True,
            level="DEBUG"
        )

        assert logger.name == "factory.test"
        assert logger.correlation_id == "factory-123"
        assert logger.include_hostname is True
        assert logger._logger.level == logging.DEBUG

    def test_create_structured_logger_defaults(self):
        """Test create_structured_logger with default values."""
        logger = create_structured_logger(name="test")
        assert logger.name == "test"
        assert logger.correlation_id is not None
        assert logger.include_hostname is False

    def test_log_structured_function(self, caplog):
        """Test log_structured convenience function."""
        with caplog.at_level(logging.INFO):
            log_structured(
                "test_event",
                component="test.component",
                level="info",
                key="value"
            )

        # Verify log was created
        assert any("test_event" in record.message for record in caplog.records)

    def test_global_structured_logger(self):
        """Test global structured logger getter/setter."""
        # Get default global logger
        logger1 = get_global_structured_logger()
        assert logger1.name == "deepspeed"

        # Set custom global logger
        custom_logger = StructuredLogger("custom", correlation_id="global-test")
        set_global_structured_logger(custom_logger)

        logger2 = get_global_structured_logger()
        assert logger2.correlation_id == "global-test"

        # Reset for other tests
        set_global_structured_logger(None)


class TestStructuredLoggingConfig:
    """Test cases for structured logging configuration."""

    def test_default_config(self):
        """Test default configuration values."""
        config = DeepSpeedStructuredLoggingConfig()

        assert config.enabled is False
        assert config.format == "json"
        assert config.correlation_id is None
        assert config.include_hostname is False
        assert config.log_level == "INFO"
        assert config.sampling is not None
        assert config.sampling.enabled is False
        assert config.sampling.rate == 1.0

    def test_config_with_custom_values(self):
        """Test configuration with custom values."""
        config = DeepSpeedStructuredLoggingConfig(
            enabled=True,
            format="json",
            correlation_id="custom-123",
            include_hostname=True,
            log_level="DEBUG"
        )

        assert config.enabled is True
        assert config.correlation_id == "custom-123"
        assert config.include_hostname is True
        assert config.log_level == "DEBUG"

    def test_config_with_sampling(self):
        """Test configuration with sampling settings."""
        config = DeepSpeedStructuredLoggingConfig(
            enabled=True,
            sampling={
                "enabled": True,
                "rate": 0.5
            }
        )

        assert config.sampling.enabled is True
        assert config.sampling.rate == 0.5

    def test_get_structured_logging_config_empty(self):
        """Test getting config from empty param dict."""
        config = get_structured_logging_config({})
        assert config.enabled is False

    def test_get_structured_logging_config_with_logging_section(self):
        """Test getting config from param dict with logging section."""
        param_dict = {
            "logging": {
                "structured": True,
                "correlation_id": "test-123",
                "include_hostname": True,
                "log_level": "DEBUG"
            }
        }

        config = get_structured_logging_config(param_dict)
        assert config.enabled is True
        assert config.correlation_id == "test-123"
        assert config.include_hostname is True
        assert config.log_level == "DEBUG"

    def test_get_structured_logging_config_shorthand(self):
        """Test getting config with shorthand structured: true."""
        param_dict = {
            "logging": {
                "structured": True
            }
        }

        config = get_structured_logging_config(param_dict)
        assert config.enabled is True

    def test_sampling_config_defaults(self):
        """Test sampling configuration defaults."""
        config = DeepSpeedStructuredLoggingSamplingConfig()
        assert config.enabled is False
        assert config.rate == 1.0


class TestTimestampFormat:
    """Test cases for timestamp formatting."""

    def test_timestamp_iso8601_format(self):
        """Test that timestamps are in ISO 8601 format."""
        logger = StructuredLogger("test")
        entry = logger._build_entry("INFO", "test_event")

        timestamp = entry["timestamp"]
        assert timestamp.endswith("Z")
        # Should be parseable as ISO format
        from datetime import datetime
        datetime.fromisoformat(timestamp.replace("Z", "+00:00"))


class TestDataSerialization:
    """Test cases for data serialization."""

    def test_serialize_basic_types(self):
        """Test serialization of basic types."""
        logger = StructuredLogger("test")
        entry = logger._build_entry(
            "INFO",
            "test",
            string="value",
            integer=42,
            floating=3.14,
            boolean=True,
            none_value=None
        )

        data = entry["data"]
        assert data["string"] == "value"
        assert data["integer"] == 42
        assert data["floating"] == 3.14
        assert data["boolean"] is True
        assert data["none_value"] is None

    def test_serialize_nested_data(self):
        """Test serialization of nested data structures."""
        logger = StructuredLogger("test")
        entry = logger._build_entry(
            "INFO",
            "test",
            nested={"key": "value", "number": 123},
            array=[1, 2, 3]
        )

        data = entry["data"]
        assert data["nested"]["key"] == "value"
        assert data["array"] == [1, 2, 3]
