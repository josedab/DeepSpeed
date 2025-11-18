# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import pytest
import json

from deepspeed.runtime.config import DeepSpeedConfig
from deepspeed.utils.config import (
    DeepSpeedStructuredLoggingConfig,
    get_structured_logging_config,
)

from unit.common import DistributedTest


@pytest.fixture
def base_config():
    """Base DeepSpeed configuration for testing."""
    config_dict = {
        "train_batch_size": 1,
        "optimizer": {
            "type": "Adam",
            "params": {
                "lr": 0.00015
            }
        },
    }
    return config_dict


class TestStructuredLoggingConfig(DistributedTest):
    """Test structured logging configuration loading."""

    world_size = 1

    def test_default_structured_logging_disabled(self, base_config):
        """Test that structured logging is disabled by default."""
        ds_config = DeepSpeedConfig(base_config)
        assert ds_config.structured_logging_config.enabled is False
        assert ds_config.structured_logging_config.format == "json"

    def test_structured_logging_enabled(self, base_config):
        """Test enabling structured logging."""
        base_config["logging"] = {
            "structured": True
        }
        ds_config = DeepSpeedConfig(base_config)
        assert ds_config.structured_logging_config.enabled is True

    def test_structured_logging_full_config(self, base_config):
        """Test structured logging with full configuration."""
        base_config["logging"] = {
            "structured": True,
            "correlation_id": "test-run-123",
            "include_hostname": True,
            "log_level": "DEBUG"
        }
        ds_config = DeepSpeedConfig(base_config)

        config = ds_config.structured_logging_config
        assert config.enabled is True
        assert config.correlation_id == "test-run-123"
        assert config.include_hostname is True
        assert config.log_level == "DEBUG"

    def test_structured_logging_sampling_config(self, base_config):
        """Test structured logging with sampling configuration."""
        base_config["logging"] = {
            "structured": True,
            "log_sampling": {
                "enabled": True,
                "rate": 0.5
            }
        }
        ds_config = DeepSpeedConfig(base_config)

        config = ds_config.structured_logging_config
        assert config.enabled is True
        assert config.sampling.enabled is True
        assert config.sampling.rate == 0.5


class TestGetStructuredLoggingConfig:
    """Test the get_structured_logging_config function."""

    def test_empty_param_dict(self):
        """Test with empty parameter dictionary."""
        config = get_structured_logging_config({})
        assert config.enabled is False
        assert config.format == "json"

    def test_none_param_dict(self):
        """Test with None parameter dictionary."""
        config = get_structured_logging_config(None)
        assert config.enabled is False

    def test_no_logging_section(self):
        """Test with param dict without logging section."""
        param_dict = {
            "train_batch_size": 32,
            "optimizer": {"type": "Adam"}
        }
        config = get_structured_logging_config(param_dict)
        assert config.enabled is False

    def test_shorthand_structured_true(self):
        """Test shorthand structured: true configuration."""
        param_dict = {
            "logging": {
                "structured": True
            }
        }
        config = get_structured_logging_config(param_dict)
        assert config.enabled is True

    def test_shorthand_structured_false(self):
        """Test shorthand structured: false configuration."""
        param_dict = {
            "logging": {
                "structured": False
            }
        }
        config = get_structured_logging_config(param_dict)
        assert config.enabled is False

    def test_full_logging_config(self):
        """Test full logging configuration."""
        param_dict = {
            "logging": {
                "structured": True,
                "format": "json",
                "correlation_id": "my-training-run",
                "include_hostname": True,
                "log_level": "WARNING",
                "log_sampling": {
                    "enabled": True,
                    "rate": 0.1
                }
            }
        }
        config = get_structured_logging_config(param_dict)

        assert config.enabled is True
        assert config.format == "json"
        assert config.correlation_id == "my-training-run"
        assert config.include_hostname is True
        assert config.log_level == "WARNING"
        assert config.sampling.enabled is True
        assert config.sampling.rate == 0.1


class TestStructuredLoggingConfigModel:
    """Test DeepSpeedStructuredLoggingConfig model."""

    def test_default_values(self):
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

    def test_custom_values(self):
        """Test configuration with custom values."""
        config = DeepSpeedStructuredLoggingConfig(
            enabled=True,
            format="json",
            correlation_id="custom-id",
            include_hostname=True,
            log_level="DEBUG",
            sampling={
                "enabled": True,
                "rate": 0.5
            }
        )

        assert config.enabled is True
        assert config.correlation_id == "custom-id"
        assert config.include_hostname is True
        assert config.log_level == "DEBUG"
        assert config.sampling.enabled is True
        assert config.sampling.rate == 0.5

    def test_sampling_dict_conversion(self):
        """Test that sampling dict is converted to config object."""
        config = DeepSpeedStructuredLoggingConfig(
            sampling={"enabled": True, "rate": 0.25}
        )

        assert hasattr(config.sampling, 'enabled')
        assert hasattr(config.sampling, 'rate')
        assert config.sampling.enabled is True
        assert config.sampling.rate == 0.25


class TestConfigSerialization:
    """Test configuration serialization."""

    def test_json_serialization(self):
        """Test that configuration can be serialized to JSON."""
        config = DeepSpeedStructuredLoggingConfig(
            enabled=True,
            correlation_id="test-123",
            include_hostname=True,
            log_level="DEBUG"
        )

        # Should be serializable
        json_str = config.model_dump_json()
        data = json.loads(json_str)

        assert data["enabled"] is True
        assert data["correlation_id"] == "test-123"
        assert data["include_hostname"] is True
        assert data["log_level"] == "DEBUG"

    def test_dict_conversion(self):
        """Test configuration conversion to dict."""
        config = DeepSpeedStructuredLoggingConfig(
            enabled=True,
            log_level="ERROR"
        )

        data = config.model_dump()
        assert isinstance(data, dict)
        assert data["enabled"] is True
        assert data["log_level"] == "ERROR"
