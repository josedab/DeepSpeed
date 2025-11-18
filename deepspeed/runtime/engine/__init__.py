# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

"""
DeepSpeed Engine - Modular Implementation

This module provides the main DeepSpeedEngine class that serves as a facade
for the modular engine components. It maintains 100% backward compatibility
with the original monolithic engine.py while delegating to specialized
component modules for better maintainability and testability.

The modular architecture consists of:
- DeepSpeedEngineBase: Core state and properties
- EngineInitializer: Engine setup and configuration
- TrainingCoordinator: Forward/backward/step operations
- CheckpointManager: Save/load checkpoint functionality
- OptimizerManager: Optimizer wrapping and management
- GradientHandler: Gradient processing and communication
- DataManager: DataLoader creation and management
- MonitoringManager: Logging, timing, and metrics

Usage remains identical to the original engine:
    model_engine, optimizer, _, _ = deepspeed.initialize(
        model=model,
        optimizer=optimizer,
        config=config
    )

    for batch in data_loader:
        loss = model_engine(batch)
        model_engine.backward(loss)
        model_engine.step()
"""

from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from torch.utils.data import DataLoader

# Import modular components
from .base import DeepSpeedEngineBase
from .initializer import EngineInitializer
from .training import TrainingCoordinator
from .checkpoint import CheckpointManager
from .optimizer_wrapper import OptimizerManager
from .gradient_handler import GradientHandler
from .data_manager import DataManager
from .monitoring import MonitoringManager, EngineTimers

# Export list for backward compatibility
__all__ = [
    'DeepSpeedEngine',
    'EngineTimers',
    # Component classes for advanced users
    'DeepSpeedEngineBase',
    'EngineInitializer',
    'TrainingCoordinator',
    'CheckpointManager',
    'OptimizerManager',
    'GradientHandler',
    'DataManager',
    'MonitoringManager',
]


class DeepSpeedEngine(DeepSpeedEngineBase):
    """
    DeepSpeed training engine that wraps a PyTorch model for distributed training.

    This class serves as a facade that delegates to modular components while
    maintaining the exact same public API as the original monolithic engine.
    It provides:

    - Automatic mixed precision training (FP16/BF16)
    - ZeRO optimization stages 1, 2, and 3
    - Pipeline and tensor parallelism
    - Gradient accumulation and clipping
    - Distributed data parallelism
    - Checkpointing with automatic save/load
    - Learning rate scheduling
    - Monitoring and profiling

    Args:
        args: Command line arguments (optional)
        model: PyTorch model to wrap
        optimizer: PyTorch optimizer (optional, can be configured via config)
        model_parameters: Model parameters for optimizer (optional)
        training_data: Training dataset (optional)
        lr_scheduler: Learning rate scheduler (optional)
        mpu: Model parallel unit for tensor/pipeline parallelism
        dist_init_required: Whether to initialize distributed (default: None, auto-detect)
        collate_fn: Collate function for DataLoader
        config: DeepSpeed configuration dict or path to JSON file
        config_class: Configuration class to use (default: DeepSpeedConfig)
        mesh_device: Device mesh for multi-dimensional parallelism
        dont_change_device: If True, don't move model to device

    Example:
        >>> import deepspeed
        >>> model = MyModel()
        >>> optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        >>> engine, optimizer, _, _ = deepspeed.initialize(
        ...     model=model,
        ...     optimizer=optimizer,
        ...     config="ds_config.json"
        ... )
        >>> for batch in train_loader:
        ...     loss = engine(batch)
        ...     engine.backward(loss)
        ...     engine.step()
    """

    def __init__(self,
                 args=None,
                 model=None,
                 optimizer=None,
                 model_parameters=None,
                 training_data=None,
                 lr_scheduler=None,
                 mpu=None,
                 dist_init_required: Optional[bool] = None,
                 collate_fn=None,
                 config=None,
                 config_class=None,
                 mesh_device=None,
                 dont_change_device: bool = False):
        """Initialize the DeepSpeed engine with modular components."""

        # Initialize base class first (sets up basic state)
        super().__init__(
            args=args,
            model=model,
            config=config,
            config_class=config_class,
            mpu=mpu,
            dist_init_required=dist_init_required,
        )

        # Create monitoring manager first (needed by other components for timing)
        self._monitoring = MonitoringManager(self)

        # Create the initializer component
        self._initializer = EngineInitializer(
            engine=self,
            model=model,
            optimizer=optimizer,
            model_parameters=model_parameters,
            training_data=training_data,
            lr_scheduler=lr_scheduler,
            mpu=mpu,
            dist_init_required=dist_init_required,
            collate_fn=collate_fn,
            config=config,
            mesh_device=mesh_device,
            dont_change_device=dont_change_device,
        )

        # Create optimizer manager
        self._optimizer_manager = OptimizerManager(self)

        # Create gradient handler
        self._gradient_handler = GradientHandler(self)

        # Create data manager
        self._data_manager = DataManager(
            engine=self,
            training_data=training_data,
            collate_fn=collate_fn,
        )

        # Create training coordinator
        self._trainer = TrainingCoordinator(self)

        # Create checkpoint manager
        self._checkpointer = CheckpointManager(self)

        # Run initialization sequence
        self._initializer.initialize()

        # Mark engine as initialized
        self._is_initialized = True

    # =========================================================================
    # Training Methods - Delegated to TrainingCoordinator
    # =========================================================================

    def forward(self, *inputs, **kwargs):
        """
        Forward pass through the model.

        This method handles the forward pass, including any necessary
        preprocessing for mixed precision training.

        Args:
            *inputs: Input tensors to the model
            **kwargs: Additional keyword arguments for the model

        Returns:
            Model output (typically loss or predictions)
        """
        return self._trainer.forward(*inputs, **kwargs)

    def __call__(self, *inputs, **kwargs):
        """Callable interface for forward pass."""
        return self.forward(*inputs, **kwargs)

    def backward(self, loss, retain_graph: bool = False, scale_wrt_gas: bool = True):
        """
        Backward pass to compute gradients.

        Handles gradient scaling for mixed precision and gradient accumulation.

        Args:
            loss: Loss tensor to backpropagate
            retain_graph: Whether to retain computation graph (default: False)
            scale_wrt_gas: Scale loss with respect to gradient accumulation steps (default: True)
        """
        return self._trainer.backward(loss, retain_graph=retain_graph, scale_wrt_gas=scale_wrt_gas)

    def step(self, lr_kwargs=None):
        """
        Perform optimization step.

        Updates model parameters, handles gradient clipping, and steps
        the learning rate scheduler if configured.

        Args:
            lr_kwargs: Additional arguments for LR scheduler step (optional)

        Returns:
            Boolean indicating if step was performed (False during gradient accumulation)
        """
        return self._trainer.step(lr_kwargs=lr_kwargs)

    def train(self, mode: bool = True):
        """
        Set the engine to training mode.

        Args:
            mode: Training mode flag (default: True)

        Returns:
            self for chaining
        """
        return self._trainer.train(mode=mode)

    def eval(self):
        """
        Set the engine to evaluation mode.

        Returns:
            self for chaining
        """
        return self._trainer.eval()

    def zero_grad(self):
        """
        Zero out gradients.

        Zeros gradients on the optimizer or model parameters as appropriate
        for the current configuration (ZeRO stage, etc.).
        """
        return self._trainer.zero_grad()

    def is_gradient_accumulation_boundary(self) -> bool:
        """
        Check if current step is a gradient accumulation boundary.

        Returns:
            True if this is a boundary step where optimization should occur
        """
        return self._trainer.is_gradient_accumulation_boundary()

    def set_gradient_accumulation_boundary(self, is_boundary: bool):
        """
        Manually set gradient accumulation boundary.

        Args:
            is_boundary: Whether this step is an accumulation boundary
        """
        return self._trainer.set_gradient_accumulation_boundary(is_boundary)

    @contextmanager
    def no_sync(self):
        """
        Context manager to disable gradient synchronization.

        Useful for gradient accumulation to avoid unnecessary all-reduce
        operations until the accumulation boundary.

        Example:
            >>> for i, batch in enumerate(data_loader):
            ...     if (i + 1) % accumulation_steps != 0:
            ...         with engine.no_sync():
            ...             loss = engine(batch)
            ...             engine.backward(loss)
            ...     else:
            ...         loss = engine(batch)
            ...         engine.backward(loss)
            ...         engine.step()
        """
        with self._trainer.no_sync():
            yield

    # =========================================================================
    # Checkpoint Methods - Delegated to CheckpointManager
    # =========================================================================

    def save_checkpoint(self,
                        save_dir: str,
                        tag: Optional[str] = None,
                        client_state: Dict[str, Any] = {},
                        save_latest: bool = True,
                        exclude_frozen_parameters: bool = False):
        """
        Save training checkpoint.

        Saves model state, optimizer state, and scheduler state to disk.
        Supports ZeRO-optimized saving and universal checkpoints.

        Args:
            save_dir: Directory to save checkpoint
            tag: Checkpoint tag/name (default: auto-generated from global step)
            client_state: Additional client state to save
            save_latest: Whether to update 'latest' symlink (default: True)
            exclude_frozen_parameters: Exclude frozen params from checkpoint (default: False)

        Returns:
            Tuple of (save_dir, tag) for the saved checkpoint
        """
        return self._checkpointer.save_checkpoint(
            save_dir=save_dir,
            tag=tag,
            client_state=client_state,
            save_latest=save_latest,
            exclude_frozen_parameters=exclude_frozen_parameters,
        )

    def load_checkpoint(self,
                        load_dir: str,
                        tag: Optional[str] = None,
                        load_module_strict: bool = True,
                        load_optimizer_states: bool = True,
                        load_lr_scheduler_states: bool = True,
                        load_module_only: bool = False,
                        custom_load_fn: Optional[callable] = None):
        """
        Load training checkpoint.

        Restores model state, optimizer state, and scheduler state from disk.

        Args:
            load_dir: Directory containing checkpoint
            tag: Checkpoint tag to load (default: latest)
            load_module_strict: Strict loading for model state (default: True)
            load_optimizer_states: Load optimizer states (default: True)
            load_lr_scheduler_states: Load LR scheduler states (default: True)
            load_module_only: Only load model, not optimizer/scheduler (default: False)
            custom_load_fn: Custom function for loading (optional)

        Returns:
            Tuple of (load_path, client_state) or None if no checkpoint found
        """
        return self._checkpointer.load_checkpoint(
            load_dir=load_dir,
            tag=tag,
            load_module_strict=load_module_strict,
            load_optimizer_states=load_optimizer_states,
            load_lr_scheduler_states=load_lr_scheduler_states,
            load_module_only=load_module_only,
            custom_load_fn=custom_load_fn,
        )

    def module_state_dict(self, destination=None, prefix: str = '', keep_vars: bool = False):
        """
        Get the model state dict.

        Returns the state dict of the underlying model (unwrapped from
        any DeepSpeed wrappers).

        Args:
            destination: Optional destination dict
            prefix: Prefix for state dict keys
            keep_vars: Keep variables instead of detaching (default: False)

        Returns:
            State dictionary of the model
        """
        return self._checkpointer.module_state_dict(
            destination=destination,
            prefix=prefix,
            keep_vars=keep_vars,
        )

    def load_module_state_dict(self, state_dict: Dict[str, Any], strict: bool = True, custom_load_fn: Optional[callable] = None):
        """
        Load model state dict.

        Args:
            state_dict: State dictionary to load
            strict: Strict loading mode (default: True)
            custom_load_fn: Custom loading function (optional)
        """
        return self._checkpointer.load_module_state_dict(
            state_dict=state_dict,
            strict=strict,
            custom_load_fn=custom_load_fn,
        )

    # =========================================================================
    # Data Methods - Delegated to DataManager
    # =========================================================================

    def deepspeed_io(self,
                     dataset,
                     batch_size: Optional[int] = None,
                     route: str = "train",
                     pin_memory: bool = True,
                     data_sampler=None,
                     collate_fn=None,
                     num_local_io_workers: Optional[int] = None) -> DataLoader:
        """
        Create a DeepSpeed optimized DataLoader.

        Creates a DataLoader with DeepSpeed optimizations including
        distributed sampling and optimal worker configuration.

        Args:
            dataset: PyTorch dataset
            batch_size: Batch size (default: from config)
            route: Data route type - "train" or "eval" (default: "train")
            pin_memory: Pin memory for faster GPU transfer (default: True)
            data_sampler: Custom sampler (optional)
            collate_fn: Collate function (optional)
            num_local_io_workers: Number of data loading workers (optional)

        Returns:
            Configured DataLoader instance
        """
        return self._data_manager.deepspeed_io(
            dataset=dataset,
            batch_size=batch_size,
            route=route,
            pin_memory=pin_memory,
            data_sampler=data_sampler,
            collate_fn=collate_fn,
            num_local_io_workers=num_local_io_workers,
        )

    # =========================================================================
    # Gradient Methods - Delegated to GradientHandler
    # =========================================================================

    def allreduce_gradients(self, bucket_size: int = 500000000):
        """
        All-reduce gradients across data parallel ranks.

        Args:
            bucket_size: Size of communication buckets in bytes (default: 500MB)
        """
        return self._gradient_handler.allreduce_gradients(bucket_size=bucket_size)

    def clip_fp32_gradients(self):
        """
        Clip FP32 gradients by configured norm.

        Applies gradient clipping based on the clip_grad configuration.
        """
        return self._gradient_handler.clip_fp32_gradients()

    def buffered_allreduce_fallback(self,
                                    grads: Optional[List[torch.Tensor]] = None,
                                    elements_per_buffer: int = 500000000):
        """
        Fallback buffered all-reduce for gradients.

        Used when the primary all-reduce method is not applicable.

        Args:
            grads: List of gradient tensors (optional, uses model grads if None)
            elements_per_buffer: Buffer size in elements (default: 500M)
        """
        return self._gradient_handler.buffered_allreduce_fallback(
            grads=grads,
            elements_per_buffer=elements_per_buffer,
        )

    def get_gradients(self) -> List[torch.Tensor]:
        """
        Get list of gradient tensors.

        Returns:
            List of gradient tensors from model parameters
        """
        return self._gradient_handler.get_gradients()

    def set_gradients(self, gradients: List[torch.Tensor]):
        """
        Set gradients on model parameters.

        Args:
            gradients: List of gradient tensors to set
        """
        return self._gradient_handler.set_gradients(gradients)

    # =========================================================================
    # Monitoring Methods - Delegated to MonitoringManager
    # =========================================================================

    @property
    def timers(self) -> EngineTimers:
        """Get the engine timers for profiling."""
        return self._monitoring.timers

    def wall_clock_breakdown(self) -> bool:
        """Check if wall clock breakdown is enabled."""
        return self._monitoring.wall_clock_breakdown()

    def memory_breakdown(self) -> bool:
        """Check if memory breakdown is enabled."""
        return self._monitoring.memory_breakdown()

    def log_summary(self):
        """Log training summary statistics."""
        return self._monitoring.log_summary()

    def set_client_timer(self, name: str, timer):
        """
        Register a client timer for tracking.

        Args:
            name: Timer name
            timer: Timer instance
        """
        return self._monitoring.set_client_timer(name, timer)

    def get_client_timer(self, name: str):
        """
        Get a registered client timer.

        Args:
            name: Timer name

        Returns:
            Timer instance or None
        """
        return self._monitoring.get_client_timer(name)

    # =========================================================================
    # Optimizer Management Methods - Delegated to OptimizerManager
    # =========================================================================

    def get_lr(self) -> List[float]:
        """
        Get current learning rates.

        Returns:
            List of learning rates for each parameter group
        """
        return self._optimizer_manager.get_lr()

    def set_lr(self, lr: float):
        """
        Set learning rate for all parameter groups.

        Args:
            lr: New learning rate value
        """
        return self._optimizer_manager.set_lr(lr)

    def get_mom(self) -> List[Tuple[float, ...]]:
        """
        Get current momentum values.

        Returns:
            List of momentum values for each parameter group
        """
        return self._optimizer_manager.get_mom()

    def set_mom(self, mom: Union[float, Tuple[float, ...]]):
        """
        Set momentum for all parameter groups.

        Args:
            mom: New momentum value(s)
        """
        return self._optimizer_manager.set_mom(mom)

    # =========================================================================
    # Additional Public Methods
    # =========================================================================

    def compile(self, backend: str = "inductor", **kwargs):
        """
        Compile the model using torch.compile (DeepCompile integration).

        Applies torch.compile to the underlying model for potential
        performance improvements.

        Args:
            backend: Compilation backend (default: "inductor")
            **kwargs: Additional arguments for torch.compile

        Returns:
            self for chaining
        """
        if hasattr(self.module, 'compile'):
            self.module.compile(backend=backend, **kwargs)
        else:
            import torch
            self.module = torch.compile(self.module, backend=backend, **kwargs)
        return self

    def destroy(self):
        """
        Cleanup engine resources.

        Should be called when done with the engine to free resources
        and clean up any background processes.
        """
        # Clean up monitoring
        if hasattr(self, '_monitoring'):
            self._monitoring.cleanup()

        # Clean up data manager
        if hasattr(self, '_data_manager'):
            self._data_manager.cleanup()

        # Clean up optimizer manager
        if hasattr(self, '_optimizer_manager'):
            self._optimizer_manager.cleanup()

        # Clean up checkpoint manager
        if hasattr(self, '_checkpointer'):
            self._checkpointer.cleanup()

        # Clean up trainer
        if hasattr(self, '_trainer'):
            self._trainer.cleanup()

        # Clean up gradient handler
        if hasattr(self, '_gradient_handler'):
            self._gradient_handler.cleanup()

        # Mark as not initialized
        self._is_initialized = False

    def offload_states(self,
                       include: List[str] = None,
                       device: str = "cpu",
                       pin_memory: bool = True,
                       non_blocking: bool = False):
        """
        Offload optimizer/model states to specified device.

        Useful for reducing GPU memory during inference or between
        training phases.

        Args:
            include: List of state types to offload (e.g., ["optimizer", "parameters"])
            device: Target device for offloading (default: "cpu")
            pin_memory: Pin memory for CPU tensors (default: True)
            non_blocking: Use non-blocking transfers (default: False)
        """
        if hasattr(self.optimizer, 'offload_states'):
            self.optimizer.offload_states(
                include=include,
                device=device,
                pin_memory=pin_memory,
                non_blocking=non_blocking,
            )

    def reload_states(self, non_blocking: bool = False):
        """
        Reload previously offloaded states back to GPU.

        Args:
            non_blocking: Use non-blocking transfers (default: False)
        """
        if hasattr(self.optimizer, 'reload_states'):
            self.optimizer.reload_states(non_blocking=non_blocking)

    def empty_partition_cache(self):
        """
        Empty the parameter partition cache.

        Frees memory used by ZeRO stage 3 parameter caching.
        Useful when transitioning between training and inference.
        """
        if hasattr(self.optimizer, 'empty_partition_cache'):
            self.optimizer.empty_partition_cache()

        # Also empty any module-level caches
        if hasattr(self.module, 'empty_partition_cache'):
            self.module.empty_partition_cache()

    def partition_all_parameters(self):
        """
        Partition all parameters for ZeRO stage 3.

        Forces partitioning of all model parameters across data
        parallel ranks.
        """
        if hasattr(self.module, 'partition_all_parameters'):
            self.module.partition_all_parameters()

    def gather_all_parameters(self):
        """
        Gather all partitioned parameters.

        Collects all model parameters from their partitioned state
        for operations requiring full parameters.
        """
        if hasattr(self.module, 'gather_all_parameters'):
            self.module.gather_all_parameters()

    # =========================================================================
    # Context Managers
    # =========================================================================

    @contextmanager
    def inference_mode(self):
        """
        Context manager for inference mode.

        Sets up the engine for inference with appropriate optimizations
        and restores training state afterward.

        Example:
            >>> with engine.inference_mode():
            ...     output = engine(input_batch)
        """
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                yield
        finally:
            if was_training:
                self.train()

    @contextmanager
    def gather_parameters(self):
        """
        Context manager to gather ZeRO-3 partitioned parameters.

        Temporarily gathers all parameters for operations that need
        full access to model parameters.

        Example:
            >>> with engine.gather_parameters():
            ...     for name, param in engine.module.named_parameters():
            ...         print(f"{name}: {param.shape}")
        """
        if hasattr(self.module, 'gather_parameters'):
            with self.module.gather_parameters():
                yield
        else:
            yield

    # =========================================================================
    # Properties for Component Access
    # =========================================================================

    @property
    def trainer(self) -> TrainingCoordinator:
        """Access the training coordinator component."""
        return self._trainer

    @property
    def checkpointer(self) -> CheckpointManager:
        """Access the checkpoint manager component."""
        return self._checkpointer

    @property
    def optimizer_manager(self) -> OptimizerManager:
        """Access the optimizer manager component."""
        return self._optimizer_manager

    @property
    def gradient_handler(self) -> GradientHandler:
        """Access the gradient handler component."""
        return self._gradient_handler

    @property
    def data_manager(self) -> DataManager:
        """Access the data manager component."""
        return self._data_manager

    @property
    def monitoring(self) -> MonitoringManager:
        """Access the monitoring manager component."""
        return self._monitoring

    # =========================================================================
    # String Representation
    # =========================================================================

    def __repr__(self):
        return (f"DeepSpeedEngine(\n"
                f"  model={self.module.__class__.__name__},\n"
                f"  optimizer={self.optimizer.__class__.__name__ if self.optimizer else None},\n"
                f"  fp16={self.fp16_enabled()},\n"
                f"  bf16={self.bfloat16_enabled()},\n"
                f"  zero_stage={self.zero_optimization_stage()},\n"
                f"  global_rank={self.global_rank},\n"
                f"  world_size={self.world_size}\n"
                f")")
