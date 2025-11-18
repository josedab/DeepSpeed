# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

"""
Unit tests for asynchronous checkpoint saving feature.
Based on RFC-0007: Asynchronous Checkpoint Saving
"""

import os
import time
import torch
import pytest

import deepspeed
from deepspeed.runtime.checkpoint_engine.async_checkpoint_engine import (
    AsyncCheckpointManager,
    StagingBuffer,
    AsyncCheckpointConfig,
    AsyncCheckpointEngine,
    AsyncZeROCheckpoint,
    create_async_checkpoint_config,
    _parse_size_string
)
from deepspeed.runtime.model_checkpointing.config import get_checkpoint_config, _parse_size_param
from deepspeed.runtime.model_checkpointing.constants import (
    CHECKPOINT_ASYNC_SAVE,
    CHECKPOINT_STAGING_BUFFER_SIZE,
    CHECKPOINT_MAX_PENDING,
    CHECKPOINT_SAVE_ON_SIGTERM
)

from unit.common import DistributedTest
from unit.simple_model import SimpleModel


class TestStagingBuffer:
    """Tests for StagingBuffer class."""

    def test_initialization(self):
        """Test staging buffer initialization."""
        buffer = StagingBuffer(1024 * 1024)  # 1MB
        assert buffer._size_bytes == 1024 * 1024
        assert not buffer._allocated
        buffer.cleanup()

    def test_stage_tensor_cpu(self):
        """Test staging CPU tensor."""
        buffer = StagingBuffer(1024 * 1024)
        tensor = torch.randn(100, 100)
        staged = buffer.stage_tensor(tensor)

        assert staged.shape == tensor.shape
        assert torch.allclose(staged, tensor)
        assert id(staged) != id(tensor)  # Should be a copy
        buffer.cleanup()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_stage_tensor_gpu(self):
        """Test staging GPU tensor."""
        buffer = StagingBuffer(1024 * 1024)
        tensor = torch.randn(100, 100).cuda()
        staged = buffer.stage_tensor(tensor)

        assert staged.shape == tensor.shape
        assert staged.device.type == 'cpu'  # Should be copied to CPU
        assert torch.allclose(staged, tensor.cpu())
        buffer.cleanup()

    def test_stage_state_dict(self):
        """Test staging a state dictionary."""
        buffer = StagingBuffer(1024 * 1024)
        state_dict = {
            'weight': torch.randn(10, 10),
            'bias': torch.randn(10),
            'nested': {
                'inner': torch.randn(5, 5)
            },
            'scalar': 42,
            'list_val': [1, 2, 3]
        }

        staged = buffer.stage_state_dict(state_dict)

        assert torch.allclose(staged['weight'], state_dict['weight'])
        assert torch.allclose(staged['bias'], state_dict['bias'])
        assert torch.allclose(staged['nested']['inner'], state_dict['nested']['inner'])
        assert staged['scalar'] == 42
        assert staged['list_val'] == [1, 2, 3]
        buffer.cleanup()

    def test_reset(self):
        """Test buffer reset."""
        buffer = StagingBuffer(1024 * 1024)
        buffer._offset = 100
        buffer.reset()
        assert buffer._offset == 0
        buffer.cleanup()


class TestAsyncCheckpointConfig:
    """Tests for AsyncCheckpointConfig."""

    def test_default_config(self):
        """Test default configuration values."""
        config = AsyncCheckpointConfig()
        assert config.enabled == False
        assert config.staging_buffer_size == 2 * (1024 ** 3)
        assert config.max_pending_checkpoints == 2
        assert config.save_on_sigterm == True

    def test_custom_config(self):
        """Test custom configuration values."""
        config = AsyncCheckpointConfig(
            enabled=True,
            staging_buffer_size=1024 * 1024,
            max_pending_checkpoints=4,
            save_on_sigterm=False
        )
        assert config.enabled == True
        assert config.staging_buffer_size == 1024 * 1024
        assert config.max_pending_checkpoints == 4
        assert config.save_on_sigterm == False


class TestSizeStringParsing:
    """Tests for size string parsing utilities."""

    def test_parse_bytes(self):
        """Test parsing byte values."""
        assert _parse_size_string("1024B") == 1024
        assert _parse_size_string("512b") == 512

    def test_parse_kilobytes(self):
        """Test parsing kilobyte values."""
        assert _parse_size_string("1KB") == 1024
        assert _parse_size_string("2kb") == 2048

    def test_parse_megabytes(self):
        """Test parsing megabyte values."""
        assert _parse_size_string("1MB") == 1024 * 1024
        assert _parse_size_string("10mb") == 10 * 1024 * 1024

    def test_parse_gigabytes(self):
        """Test parsing gigabyte values."""
        assert _parse_size_string("1GB") == 1024 ** 3
        assert _parse_size_string("2gb") == 2 * (1024 ** 3)

    def test_parse_plain_number(self):
        """Test parsing plain numbers."""
        assert _parse_size_string("1024") == 1024

    def test_parse_size_param_int(self):
        """Test _parse_size_param with int."""
        assert _parse_size_param(1024) == 1024

    def test_parse_size_param_string(self):
        """Test _parse_size_param with string."""
        assert _parse_size_param("2GB") == 2 * (1024 ** 3)


class TestCheckpointConfigParsing:
    """Tests for checkpoint configuration parsing."""

    def test_async_config_from_dict(self):
        """Test parsing async config from dictionary."""
        param_dict = {
            'checkpoint': {
                'async_save': True,
                'staging_buffer_size': '1GB',
                'max_pending_checkpoints': 3,
                'save_on_sigterm': False
            }
        }

        config = get_checkpoint_config(param_dict)

        assert config[CHECKPOINT_ASYNC_SAVE] == True
        assert config[CHECKPOINT_STAGING_BUFFER_SIZE] == 1024 ** 3
        assert config[CHECKPOINT_MAX_PENDING] == 3
        assert config[CHECKPOINT_SAVE_ON_SIGTERM] == False

    def test_default_async_config(self):
        """Test default async config values."""
        param_dict = {'checkpoint': {}}
        config = get_checkpoint_config(param_dict)

        assert config[CHECKPOINT_ASYNC_SAVE] == False
        assert config[CHECKPOINT_MAX_PENDING] == 2
        assert config[CHECKPOINT_SAVE_ON_SIGTERM] == True


class TestAsyncCheckpointEngine:
    """Tests for AsyncCheckpointEngine class."""

    def test_initialization(self):
        """Test engine initialization."""
        config = AsyncCheckpointConfig(enabled=True)
        engine = AsyncCheckpointEngine(async_config=config)

        assert engine.name == "AsyncCheckpointEngine"
        assert engine.async_config.enabled == True
        assert engine._async_manager is None  # Not initialized until engine set

    def test_save_and_load(self, tmpdir):
        """Test synchronous save and load."""
        engine = AsyncCheckpointEngine()

        state_dict = {'weight': torch.randn(10, 10)}
        path = os.path.join(tmpdir, 'test.pt')

        engine.save(state_dict, path)
        loaded = engine.load(path)

        assert torch.allclose(loaded['weight'], state_dict['weight'])


class TestAsyncCheckpointManager:
    """Tests for AsyncCheckpointManager class."""

    def test_initialization(self):
        """Test manager initialization."""
        config = AsyncCheckpointConfig(
            enabled=True,
            max_pending_checkpoints=2
        )

        # Create a mock engine
        class MockEngine:
            global_steps = 100

        manager = AsyncCheckpointManager(MockEngine(), config)

        assert manager.config == config
        assert len(manager._pending_saves) == 0
        assert manager.get_pending_count() == 0

        manager.cleanup()

    def test_has_pending_checkpoints(self):
        """Test pending checkpoint detection."""
        config = AsyncCheckpointConfig(enabled=True)

        class MockEngine:
            global_steps = 100

        manager = AsyncCheckpointManager(MockEngine(), config)

        assert not manager.has_pending_checkpoints()
        manager.cleanup()


class TestAsyncCheckpointIntegration(DistributedTest):
    """Integration tests for async checkpoint with DeepSpeed engine."""
    world_size = 1

    def test_engine_with_async_config(self, tmpdir):
        """Test DeepSpeed engine initialization with async checkpoint config."""
        config_dict = {
            "train_batch_size": 2,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 0.00015
                }
            },
            "checkpoint": {
                "async_save": True,
                "staging_buffer_size": "100MB",
                "max_pending_checkpoints": 2
            }
        }

        hidden_dim = 10
        model = SimpleModel(hidden_dim)
        model, _, _, _ = deepspeed.initialize(
            config=config_dict,
            model=model,
            model_parameters=model.parameters()
        )

        # Check that async checkpoint is configured
        assert hasattr(model, '_async_checkpoint')

        # Clean up
        if model._async_checkpoint is not None:
            model.wait_for_checkpoint()

    def test_sync_save_with_async_config(self, tmpdir):
        """Test synchronous save when async is configured."""
        config_dict = {
            "train_batch_size": 2,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 0.00015
                }
            },
            "checkpoint": {
                "async_save": True
            }
        }

        hidden_dim = 10
        model = SimpleModel(hidden_dim)
        model, _, _, _ = deepspeed.initialize(
            config=config_dict,
            model=model,
            model_parameters=model.parameters()
        )

        # Perform a training step
        data_loader = random_dataloader(
            model=model,
            total_samples=4,
            hidden_dim=hidden_dim,
            device=model.device
        )

        for batch in data_loader:
            loss = model(batch[0], batch[1])
            model.backward(loss)
            model.step()
            break

        # Test synchronous save (async_save=False explicitly)
        save_dir = os.path.join(tmpdir, 'checkpoints')
        result = model.save_checkpoint(save_dir, tag='step1', async_save=False)

        assert result == True
        assert os.path.exists(os.path.join(save_dir, 'step1'))

    def test_wait_for_checkpoint_no_pending(self, tmpdir):
        """Test wait_for_checkpoint when no checkpoints are pending."""
        config_dict = {
            "train_batch_size": 2,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 0.00015
                }
            }
        }

        hidden_dim = 10
        model = SimpleModel(hidden_dim)
        model, _, _, _ = deepspeed.initialize(
            config=config_dict,
            model=model,
            model_parameters=model.parameters()
        )

        # Should return immediately when no async configured
        result = model.wait_for_checkpoint()
        assert result == True

    def test_has_pending_checkpoints_method(self, tmpdir):
        """Test has_pending_checkpoints method."""
        config_dict = {
            "train_batch_size": 2,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 0.00015
                }
            }
        }

        hidden_dim = 10
        model = SimpleModel(hidden_dim)
        model, _, _, _ = deepspeed.initialize(
            config=config_dict,
            model=model,
            model_parameters=model.parameters()
        )

        # Should return False when no async configured
        assert model.has_pending_checkpoints() == False
        assert model.get_pending_checkpoint_count() == 0

    def test_default_sync_save(self, tmpdir):
        """Test default synchronous save behavior."""
        config_dict = {
            "train_batch_size": 2,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 0.00015
                }
            }
        }

        hidden_dim = 10
        model = SimpleModel(hidden_dim)
        model, _, _, _ = deepspeed.initialize(
            config=config_dict,
            model=model,
            model_parameters=model.parameters()
        )

        # Perform a training step
        data_loader = random_dataloader(
            model=model,
            total_samples=4,
            hidden_dim=hidden_dim,
            device=model.device
        )

        for batch in data_loader:
            loss = model(batch[0], batch[1])
            model.backward(loss)
            model.step()
            break

        # Test default save
        save_dir = os.path.join(tmpdir, 'checkpoints')
        result = model.save_checkpoint(save_dir, tag='default_test')

        assert result == True
        assert os.path.exists(os.path.join(save_dir, 'default_test'))


class TestAsyncCheckpointBackwardsCompatibility(DistributedTest):
    """Test backwards compatibility with existing checkpoint behavior."""
    world_size = 1

    def test_no_async_config_defaults_to_sync(self, tmpdir):
        """Test that missing async config defaults to synchronous behavior."""
        config_dict = {
            "train_batch_size": 2,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 0.00015
                }
            }
        }

        hidden_dim = 10
        model = SimpleModel(hidden_dim)
        model, _, _, _ = deepspeed.initialize(
            config=config_dict,
            model=model,
            model_parameters=model.parameters()
        )

        # _async_checkpoint should be None when not configured
        assert model._async_checkpoint is None

    def test_async_save_false_uses_sync(self, tmpdir):
        """Test that async_save=False uses synchronous save."""
        config_dict = {
            "train_batch_size": 2,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 0.00015
                }
            },
            "checkpoint": {
                "async_save": False
            }
        }

        hidden_dim = 10
        model = SimpleModel(hidden_dim)
        model, _, _, _ = deepspeed.initialize(
            config=config_dict,
            model=model,
            model_parameters=model.parameters()
        )

        # _async_checkpoint should be None when async_save is False
        assert model._async_checkpoint is None


# Helper function to create random data loader
def random_dataloader(model, total_samples, hidden_dim, device):
    """Create a random data loader for testing."""
    batch_size = model.train_micro_batch_size_per_gpu()

    train_data = torch.randn(total_samples, hidden_dim, device=device)
    train_label = torch.empty(total_samples, dtype=torch.long, device=device).random_(hidden_dim)

    train_dataset = torch.utils.data.TensorDataset(train_data, train_label)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size)

    return train_loader
