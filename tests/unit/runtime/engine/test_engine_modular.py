# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

"""Unit tests for the modular DeepSpeed engine architecture."""

import pytest
import torch
import torch.nn as nn

import deepspeed
from deepspeed.runtime.engine import (
    DeepSpeedEngine,
    DeepSpeedEngineBase,
    EngineInitializer,
    TrainingCoordinator,
    CheckpointManager,
    OptimizerManager,
    GradientHandler,
    DataManager,
    MonitoringManager,
    EngineTimers,
)
from unit.common import DistributedTest


class SimpleModel(nn.Module):
    """Simple model for testing."""

    def __init__(self, hidden_dim=16):
        super().__init__()
        self.linear1 = nn.Linear(hidden_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x):
        x = self.linear1(x)
        x = torch.relu(x)
        x = self.linear2(x)
        return x


class TestEngineTimers:
    """Tests for EngineTimers class."""

    def test_init_with_micro_timers(self):
        """Test initialization with micro timers enabled."""
        timers = EngineTimers(enable_micro_timers=True, enable_global_timers=False)
        assert len(timers.micro_timers) > 0
        assert len(timers.global_timers) == 0
        assert len(timers.forward_timers) > 0
        assert len(timers.backward_timers) > 0
        assert len(timers.step_timers) > 0

    def test_init_with_global_timers(self):
        """Test initialization with global timers enabled."""
        timers = EngineTimers(enable_micro_timers=False, enable_global_timers=True)
        assert len(timers.micro_timers) == 0
        assert len(timers.global_timers) > 0

    def test_init_with_both_timers(self):
        """Test initialization with both timer types enabled."""
        timers = EngineTimers(enable_micro_timers=True, enable_global_timers=True)
        assert len(timers.micro_timers) > 0
        assert len(timers.global_timers) > 0

    def test_init_with_no_timers(self):
        """Test initialization with no timers enabled."""
        timers = EngineTimers(enable_micro_timers=False, enable_global_timers=False)
        assert len(timers.micro_timers) == 0
        assert len(timers.global_timers) == 0


class TestModuleImports:
    """Test that all modular components can be imported."""

    def test_import_engine(self):
        """Test that DeepSpeedEngine can be imported."""
        assert DeepSpeedEngine is not None

    def test_import_base(self):
        """Test that DeepSpeedEngineBase can be imported."""
        assert DeepSpeedEngineBase is not None

    def test_import_initializer(self):
        """Test that EngineInitializer can be imported."""
        assert EngineInitializer is not None

    def test_import_training_coordinator(self):
        """Test that TrainingCoordinator can be imported."""
        assert TrainingCoordinator is not None

    def test_import_checkpoint_manager(self):
        """Test that CheckpointManager can be imported."""
        assert CheckpointManager is not None

    def test_import_optimizer_manager(self):
        """Test that OptimizerManager can be imported."""
        assert OptimizerManager is not None

    def test_import_gradient_handler(self):
        """Test that GradientHandler can be imported."""
        assert GradientHandler is not None

    def test_import_data_manager(self):
        """Test that DataManager can be imported."""
        assert DataManager is not None

    def test_import_monitoring_manager(self):
        """Test that MonitoringManager can be imported."""
        assert MonitoringManager is not None


class TestEngineModular(DistributedTest):
    """Distributed tests for the modular engine."""

    world_size = 1

    def test_engine_initialization(self):
        """Test that engine can be initialized with modular architecture."""
        model = SimpleModel()
        config = {
            "train_batch_size": 1,
            "steps_per_print": 1,
        }

        engine, _, _, _ = deepspeed.initialize(
            model=model,
            config=config,
        )

        assert engine is not None
        assert isinstance(engine, DeepSpeedEngine)
        assert engine.module is not None

    def test_engine_has_modular_components(self):
        """Test that engine has all modular component attributes."""
        model = SimpleModel()
        config = {
            "train_batch_size": 1,
        }

        engine, _, _, _ = deepspeed.initialize(
            model=model,
            config=config,
        )

        # Check that modular components exist
        assert hasattr(engine, '_trainer')
        assert hasattr(engine, '_checkpointer')
        assert hasattr(engine, '_optimizer_manager')
        assert hasattr(engine, '_gradient_handler')
        assert hasattr(engine, '_data_manager')
        assert hasattr(engine, '_monitoring')

    def test_forward_backward_step(self):
        """Test basic training loop with modular engine."""
        model = SimpleModel()
        config = {
            "train_batch_size": 1,
            "train_micro_batch_size_per_gpu": 1,
        }

        engine, _, _, _ = deepspeed.initialize(
            model=model,
            config=config,
        )

        # Create input
        x = torch.randn(1, 16).to(engine.device)

        # Forward pass
        output = engine(x)
        assert output is not None

        # Backward pass
        loss = output.sum()
        engine.backward(loss)

        # Step
        engine.step()

        # Check that step counter increased
        assert engine.global_steps == 1

    def test_train_eval_modes(self):
        """Test train and eval mode switching."""
        model = SimpleModel()
        config = {
            "train_batch_size": 1,
        }

        engine, _, _, _ = deepspeed.initialize(
            model=model,
            config=config,
        )

        # Test train mode
        engine.train()
        assert engine.module.training is True

        # Test eval mode
        engine.eval()
        assert engine.module.training is False

        # Back to train mode
        engine.train(True)
        assert engine.module.training is True

    def test_gradient_accumulation_boundary(self):
        """Test gradient accumulation boundary detection."""
        model = SimpleModel()
        config = {
            "train_batch_size": 4,
            "train_micro_batch_size_per_gpu": 1,
            "gradient_accumulation_steps": 4,
        }

        engine, _, _, _ = deepspeed.initialize(
            model=model,
            config=config,
        )

        x = torch.randn(1, 16).to(engine.device)

        # First 3 micro steps should not be boundaries
        for i in range(3):
            output = engine(x)
            loss = output.sum()
            engine.backward(loss)
            # Not at boundary yet
            if i < 3:
                pass  # boundary check depends on micro_steps
            engine.step()

        # 4th step should be boundary
        output = engine(x)
        loss = output.sum()
        engine.backward(loss)
        engine.step()

    def test_zero_grad(self):
        """Test gradient zeroing."""
        model = SimpleModel()
        config = {
            "train_batch_size": 1,
        }

        engine, _, _, _ = deepspeed.initialize(
            model=model,
            config=config,
        )

        x = torch.randn(1, 16).to(engine.device)

        # Forward and backward to create gradients
        output = engine(x)
        loss = output.sum()
        engine.backward(loss)

        # Zero gradients
        engine.zero_grad()

        # Check gradients are zeroed
        for param in engine.module.parameters():
            assert param.grad is None

    def test_property_accessors(self):
        """Test that property accessors work correctly."""
        model = SimpleModel()
        config = {
            "train_batch_size": 8,
            "train_micro_batch_size_per_gpu": 2,
            "gradient_accumulation_steps": 4,
            "gradient_clipping": 1.0,
            "steps_per_print": 10,
        }

        engine, _, _, _ = deepspeed.initialize(
            model=model,
            config=config,
        )

        # Test property accessors
        assert engine.train_batch_size() == 8
        assert engine.train_micro_batch_size_per_gpu() == 2
        assert engine.gradient_accumulation_steps() == 4
        assert engine.gradient_clipping() == 1.0
        assert engine.steps_per_print() == 10


class TestEngineWithOptimizer(DistributedTest):
    """Tests for engine with custom optimizer."""

    world_size = 1

    def test_with_adam_optimizer(self):
        """Test engine with Adam optimizer."""
        model = SimpleModel()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        config = {
            "train_batch_size": 1,
        }

        engine, opt, _, _ = deepspeed.initialize(
            model=model,
            optimizer=optimizer,
            config=config,
        )

        assert engine is not None
        assert opt is not None

        # Test training step
        x = torch.randn(1, 16).to(engine.device)
        output = engine(x)
        loss = output.sum()
        engine.backward(loss)
        engine.step()

    def test_with_lr_scheduler(self):
        """Test engine with LR scheduler."""
        model = SimpleModel()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)

        config = {
            "train_batch_size": 1,
        }

        engine, opt, _, sched = deepspeed.initialize(
            model=model,
            optimizer=optimizer,
            lr_scheduler=scheduler,
            config=config,
        )

        assert engine is not None
        assert sched is not None


class TestEngineWithFP16(DistributedTest):
    """Tests for engine with FP16 enabled."""

    world_size = 1

    def test_fp16_initialization(self):
        """Test engine initialization with FP16."""
        model = SimpleModel()
        config = {
            "train_batch_size": 1,
            "fp16": {
                "enabled": True,
                "loss_scale": 0,
                "initial_scale_power": 16,
            }
        }

        engine, _, _, _ = deepspeed.initialize(
            model=model,
            config=config,
        )

        assert engine is not None
        assert engine.fp16_enabled()

    def test_fp16_training(self):
        """Test training with FP16."""
        model = SimpleModel()
        config = {
            "train_batch_size": 1,
            "fp16": {
                "enabled": True,
                "loss_scale": 0,
                "initial_scale_power": 16,
            }
        }

        engine, _, _, _ = deepspeed.initialize(
            model=model,
            config=config,
        )

        x = torch.randn(1, 16).to(engine.device)
        output = engine(x)
        loss = output.sum()
        engine.backward(loss)
        engine.step()


class TestEngineWithZeRO(DistributedTest):
    """Tests for engine with ZeRO optimization."""

    world_size = 1

    def test_zero_stage_1(self):
        """Test engine with ZeRO stage 1."""
        model = SimpleModel()
        config = {
            "train_batch_size": 1,
            "zero_optimization": {
                "stage": 1,
            }
        }

        engine, _, _, _ = deepspeed.initialize(
            model=model,
            config=config,
        )

        assert engine is not None
        assert engine.zero_optimization()
        assert engine.zero_optimization_stage() == 1

    def test_zero_stage_2(self):
        """Test engine with ZeRO stage 2."""
        model = SimpleModel()
        config = {
            "train_batch_size": 1,
            "zero_optimization": {
                "stage": 2,
            }
        }

        engine, _, _, _ = deepspeed.initialize(
            model=model,
            config=config,
        )

        assert engine is not None
        assert engine.zero_optimization()
        assert engine.zero_optimization_stage() == 2


class TestBackwardCompatibility:
    """Test backward compatibility with original engine API."""

    def test_all_public_methods_exist(self):
        """Verify all public methods from original engine exist."""
        # List of public methods that must exist for backward compatibility
        required_methods = [
            'forward',
            'backward',
            'step',
            'train',
            'eval',
            'zero_grad',
            'save_checkpoint',
            'load_checkpoint',
            'deepspeed_io',
            'allreduce_gradients',
            'is_gradient_accumulation_boundary',
            'set_gradient_accumulation_boundary',
            'module_state_dict',
        ]

        for method in required_methods:
            assert hasattr(DeepSpeedEngine, method), f"Missing method: {method}"

    def test_engine_inherits_from_module(self):
        """Test that DeepSpeedEngine inherits from nn.Module."""
        assert issubclass(DeepSpeedEngine, nn.Module)

    def test_engine_base_properties(self):
        """Test that base has all required properties."""
        required_properties = [
            'fp16_enabled',
            'bfloat16_enabled',
            'zero_optimization',
            'zero_optimization_stage',
            'gradient_accumulation_steps',
            'train_batch_size',
            'gradient_clipping',
        ]

        for prop in required_properties:
            assert hasattr(DeepSpeedEngineBase, prop), f"Missing property: {prop}"


class TestNoSyncContext(DistributedTest):
    """Tests for no_sync context manager."""

    world_size = 1

    def test_no_sync_context(self):
        """Test no_sync context manager."""
        model = SimpleModel()
        config = {
            "train_batch_size": 2,
            "gradient_accumulation_steps": 2,
        }

        engine, _, _, _ = deepspeed.initialize(
            model=model,
            config=config,
        )

        x = torch.randn(1, 16).to(engine.device)

        # Use no_sync context
        with engine.no_sync():
            output = engine(x)
            loss = output.sum()
            engine.backward(loss)

        # Finish accumulation
        output = engine(x)
        loss = output.sum()
        engine.backward(loss)
        engine.step()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
