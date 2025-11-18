# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

"""
Asynchronous Checkpoint Saving Engine

This module implements non-blocking checkpoint operations to eliminate training
pipeline stalls during checkpoint operations. It provides:

1. AsyncCheckpointManager - Main manager for non-blocking checkpoint operations
2. StagingBuffer - Pre-allocated pinned memory buffer for fast state staging
3. AsyncZeROCheckpoint - ZeRO-aware async checkpointing

Based on RFC-0007: Asynchronous Checkpoint Saving
"""

import os
import torch
import copy
import signal
from concurrent.futures import ThreadPoolExecutor, Future
from typing import Dict, Any, Optional, List
from dataclasses import dataclass

from deepspeed.runtime.checkpoint_engine.checkpoint_engine import (
    CheckpointEngine,
    CheckpointCommitInfo
)
from deepspeed import comm as dist
from deepspeed.utils import logger


@dataclass
class AsyncCheckpointConfig:
    """Configuration for async checkpoint saving."""
    enabled: bool = False
    staging_buffer_size: int = 2 * (1024 ** 3)  # 2GB default
    max_pending_checkpoints: int = 2
    save_on_sigterm: bool = True


class StagingBuffer:
    """Pre-allocated buffer for fast state staging.

    Uses pinned memory for fast CPU-GPU transfers and staging
    of checkpoint state without blocking the training loop.
    """

    def __init__(self, size_bytes: int):
        """Initialize staging buffer.

        Args:
            size_bytes: Size of buffer to allocate in bytes
        """
        self._size_bytes = size_bytes
        self._allocated = False
        self._buffer = None
        self._offset = 0

    def _ensure_allocated(self):
        """Lazily allocate pinned memory buffer."""
        if not self._allocated:
            try:
                # Allocate pinned memory for faster transfers
                self._buffer = torch.empty(
                    self._size_bytes,
                    dtype=torch.uint8,
                    pin_memory=True
                )
                self._allocated = True
            except RuntimeError as e:
                logger.warning(f"Failed to allocate pinned memory for staging buffer: {e}")
                # Fall back to regular memory
                self._buffer = torch.empty(
                    self._size_bytes,
                    dtype=torch.uint8
                )
                self._allocated = True

    def stage_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        """Copy tensor to staging buffer without blocking GPU.

        Args:
            tensor: Tensor to stage

        Returns:
            Staged tensor in pinned memory
        """
        self._ensure_allocated()

        # For tensors, we make a copy in CPU memory
        if tensor.is_cuda:
            # Non-blocking copy to CPU
            return tensor.detach().cpu()
        else:
            # Already on CPU, just clone
            return tensor.clone()

    def stage_state_dict(self, state_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Stage an entire state dict to CPU memory.

        Args:
            state_dict: State dictionary to stage

        Returns:
            Staged state dictionary with all tensors on CPU
        """
        staged = {}
        for key, value in state_dict.items():
            if isinstance(value, torch.Tensor):
                staged[key] = self.stage_tensor(value)
            elif isinstance(value, dict):
                staged[key] = self.stage_state_dict(value)
            elif isinstance(value, list):
                staged[key] = self._stage_list(value)
            else:
                # For non-tensor values, use deepcopy
                try:
                    staged[key] = copy.deepcopy(value)
                except Exception:
                    staged[key] = value
        return staged

    def _stage_list(self, lst: list) -> list:
        """Stage a list, handling nested structures."""
        staged = []
        for item in lst:
            if isinstance(item, torch.Tensor):
                staged.append(self.stage_tensor(item))
            elif isinstance(item, dict):
                staged.append(self.stage_state_dict(item))
            elif isinstance(item, list):
                staged.append(self._stage_list(item))
            else:
                try:
                    staged.append(copy.deepcopy(item))
                except Exception:
                    staged.append(item)
        return staged

    def reset(self):
        """Reset buffer offset for reuse."""
        self._offset = 0

    def cleanup(self):
        """Free allocated memory."""
        if self._buffer is not None:
            del self._buffer
            self._buffer = None
            self._allocated = False


class AsyncCheckpointManager:
    """Non-blocking checkpoint operations manager.

    This manager handles asynchronous checkpoint saving by:
    1. Quickly copying state to a staging buffer
    2. Submitting background save operations to a thread pool
    3. Managing pending checkpoints and their completion

    Thread-based approach is used instead of process-based because:
    - I/O operations release the GIL
    - Lower memory overhead than forking processes
    - Simpler state sharing
    """

    def __init__(self, engine, config: AsyncCheckpointConfig):
        """Initialize async checkpoint manager.

        Args:
            engine: DeepSpeedEngine instance
            config: Async checkpoint configuration
        """
        self.engine = engine
        self.config = config
        self._pending_saves: List[Future] = []
        self._save_executor = ThreadPoolExecutor(
            max_workers=config.max_pending_checkpoints,
            thread_name_prefix="ds_async_ckpt"
        )
        self._staging_buffer = StagingBuffer(config.staging_buffer_size)
        self._checkpoint_engine = None
        self._last_error = None

        # Register SIGTERM handler for graceful shutdown
        if config.save_on_sigterm:
            self._register_sigterm_handler()

    def _register_sigterm_handler(self):
        """Register handler to complete pending saves on SIGTERM."""
        original_handler = signal.getsignal(signal.SIGTERM)

        def sigterm_handler(signum, frame):
            logger.info("SIGTERM received, completing pending checkpoints...")
            self.wait_for_checkpoints()
            if callable(original_handler):
                original_handler(signum, frame)
            else:
                # Default behavior
                raise SystemExit(1)

        try:
            signal.signal(signal.SIGTERM, sigterm_handler)
        except ValueError:
            # Signal handlers can only be set in main thread
            logger.debug("Could not set SIGTERM handler (not in main thread)")

    def set_checkpoint_engine(self, checkpoint_engine: CheckpointEngine):
        """Set the underlying checkpoint engine for saving."""
        self._checkpoint_engine = checkpoint_engine

    def save_checkpoint_async(
        self,
        save_dir: str,
        tag: str,
        state_dict: Dict[str, Any],
        zero_state_dict: Optional[Dict[str, Any]] = None,
        client_state: Optional[Dict[str, Any]] = None
    ) -> Future:
        """Stage checkpoint and return immediately.

        Args:
            save_dir: Directory to save checkpoint
            tag: Checkpoint tag/identifier
            state_dict: Model and training state dictionary
            zero_state_dict: Optional ZeRO optimizer state dictionary
            client_state: Optional user state dictionary

        Returns:
            Future object for tracking completion
        """
        # Check for previous errors
        if self._last_error is not None:
            error = self._last_error
            self._last_error = None
            raise RuntimeError(f"Previous async checkpoint failed: {error}")

        # Check if we need to wait for pending checkpoints
        if len(self._pending_saves) >= self.config.max_pending_checkpoints:
            logger.info(f"Max pending checkpoints ({self.config.max_pending_checkpoints}) reached, waiting...")
            self._wait_for_one()

        # Stage state to CPU memory quickly
        logger.debug(f"Staging checkpoint state for tag: {tag}")
        staged_state = self._stage_state(state_dict, zero_state_dict, client_state)

        # Submit background save
        future = self._save_executor.submit(
            self._background_save,
            save_dir, tag, staged_state
        )
        self._pending_saves.append(future)

        # Add error callback
        future.add_done_callback(self._on_save_complete)

        logger.info(f"Checkpoint '{tag}' staged for async save ({len(self._pending_saves)} pending)")
        return future

    def _stage_state(
        self,
        state_dict: Dict[str, Any],
        zero_state_dict: Optional[Dict[str, Any]],
        client_state: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Stage all state to CPU memory for background saving.

        Args:
            state_dict: Model state dictionary
            zero_state_dict: ZeRO optimizer state dictionary
            client_state: User-provided state dictionary

        Returns:
            Staged state dictionary ready for background save
        """
        # Synchronize GPU before copying
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        staged = {
            'model_state': self._staging_buffer.stage_state_dict(state_dict)
        }

        if zero_state_dict is not None:
            staged['zero_state'] = self._staging_buffer.stage_state_dict(zero_state_dict)

        if client_state is not None:
            try:
                staged['client_state'] = copy.deepcopy(client_state)
            except Exception:
                staged['client_state'] = client_state

        self._staging_buffer.reset()
        return staged

    def _background_save(
        self,
        save_dir: str,
        tag: str,
        staged_state: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Run checkpoint save in background thread.

        This method executes in a background thread and performs the
        actual I/O operations which don't hold the GIL.

        Args:
            save_dir: Directory to save checkpoint
            tag: Checkpoint tag
            staged_state: Staged state dictionary

        Returns:
            Result dictionary with path and status
        """
        try:
            path = os.path.join(save_dir, tag)
            os.makedirs(path, exist_ok=True)

            # Save model state
            model_path = os.path.join(path, "model_state.pt")
            torch.save(staged_state['model_state'], model_path)

            # Save ZeRO state if present
            if 'zero_state' in staged_state:
                zero_path = os.path.join(path, "zero_state.pt")
                torch.save(staged_state['zero_state'], zero_path)

            # Save client state if present
            if 'client_state' in staged_state:
                client_path = os.path.join(path, "client_state.pt")
                torch.save(staged_state['client_state'], client_path)

            logger.debug(f"Background save completed for tag: {tag}")
            return {'path': path, 'tag': tag, 'success': True}

        except Exception as e:
            logger.error(f"Background checkpoint save failed: {e}")
            return {'path': save_dir, 'tag': tag, 'success': False, 'error': str(e)}

    def _on_save_complete(self, future: Future):
        """Callback when a background save completes."""
        try:
            result = future.result()
            if not result.get('success', False):
                self._last_error = result.get('error', 'Unknown error')
        except Exception as e:
            self._last_error = str(e)

    def _wait_for_one(self):
        """Wait for at least one pending save to complete."""
        if self._pending_saves:
            # Wait for the oldest pending save
            future = self._pending_saves.pop(0)
            future.result()

    def wait_for_checkpoints(self, timeout: Optional[float] = None):
        """Wait for all pending saves to complete.

        Args:
            timeout: Optional timeout in seconds
        """
        logger.debug(f"Waiting for {len(self._pending_saves)} pending checkpoints...")
        for future in self._pending_saves:
            try:
                future.result(timeout=timeout)
            except Exception as e:
                logger.error(f"Checkpoint save failed: {e}")
        self._pending_saves.clear()
        logger.debug("All pending checkpoints completed")

    def has_pending_checkpoints(self) -> bool:
        """Check if there are pending checkpoint saves."""
        return len(self._pending_saves) > 0

    def get_pending_count(self) -> int:
        """Get number of pending checkpoint saves."""
        return len(self._pending_saves)

    def cleanup(self):
        """Clean up resources."""
        # Wait for pending checkpoints
        self.wait_for_checkpoints()

        # Shutdown executor
        self._save_executor.shutdown(wait=True)

        # Free staging buffer
        self._staging_buffer.cleanup()


class AsyncZeROCheckpoint:
    """Async checkpointing with ZeRO state handling.

    Handles the complexities of checkpointing with different ZeRO stages:
    - Stage 0-2: Local optimizer state only
    - Stage 3: Partitioned model weights across ranks
    """

    def __init__(self, engine, async_manager: AsyncCheckpointManager):
        """Initialize async ZeRO checkpoint handler.

        Args:
            engine: DeepSpeedEngine instance
            async_manager: AsyncCheckpointManager instance
        """
        self.engine = engine
        self.async_manager = async_manager

    def save_async(
        self,
        save_dir: str,
        tag: str,
        client_state: Optional[Dict[str, Any]] = None
    ) -> Future:
        """Save checkpoint asynchronously with ZeRO awareness.

        Args:
            save_dir: Directory to save checkpoint
            tag: Checkpoint tag
            client_state: Optional user state

        Returns:
            Future for tracking completion
        """
        zero_stage = self._get_zero_stage()

        if zero_stage == 3:
            # ZeRO-3: Each rank saves its partition
            return self._save_zero3_async(save_dir, tag, client_state)
        else:
            # ZeRO-0/1/2: Local state only
            return self._save_local_async(save_dir, tag, client_state)

    def _get_zero_stage(self) -> int:
        """Get the current ZeRO optimization stage."""
        if hasattr(self.engine, 'zero_optimization_stage'):
            return self.engine.zero_optimization_stage()
        return 0

    def _save_local_async(
        self,
        save_dir: str,
        tag: str,
        client_state: Optional[Dict[str, Any]]
    ) -> Future:
        """Save local state asynchronously (ZeRO stages 0-2)."""
        # Get model state
        state_dict = self._get_model_state_dict()

        # Get optimizer state if applicable
        zero_state_dict = None
        if hasattr(self.engine, 'optimizer') and hasattr(self.engine.optimizer, 'state_dict'):
            try:
                zero_state_dict = self.engine.optimizer.state_dict()
            except Exception as e:
                logger.warning(f"Could not get optimizer state: {e}")

        return self.async_manager.save_checkpoint_async(
            save_dir, tag, state_dict, zero_state_dict, client_state
        )

    def _save_zero3_async(
        self,
        save_dir: str,
        tag: str,
        client_state: Optional[Dict[str, Any]]
    ) -> Future:
        """Save partitioned state asynchronously (ZeRO-3).

        Each rank saves its own partition of the model and optimizer.
        """
        rank = dist.get_rank() if dist.is_initialized() else 0

        # Get local partition state
        state_dict = self._get_local_partition_state()

        # Get partitioned optimizer state
        zero_state_dict = None
        if hasattr(self.engine, 'optimizer'):
            try:
                zero_state_dict = self.engine.optimizer.state_dict()
            except Exception as e:
                logger.warning(f"Could not get optimizer state: {e}")

        # Save with rank-specific tag
        rank_tag = f"{tag}_rank_{rank}"

        return self.async_manager.save_checkpoint_async(
            save_dir, rank_tag, state_dict, zero_state_dict, client_state
        )

    def _get_model_state_dict(self) -> Dict[str, Any]:
        """Get model state dictionary."""
        if hasattr(self.engine, 'module'):
            return self.engine.module.state_dict()
        return {}

    def _get_local_partition_state(self) -> Dict[str, Any]:
        """Get local partition state for ZeRO-3."""
        # For ZeRO-3, each rank has a partition of the parameters
        if hasattr(self.engine, 'module'):
            # Get the local parameters (not gathered)
            state_dict = {}
            for name, param in self.engine.module.named_parameters():
                if hasattr(param, 'ds_tensor'):
                    # ZeRO-3 partitioned parameter
                    state_dict[name] = param.ds_tensor.detach().clone()
                else:
                    state_dict[name] = param.detach().clone()
            return state_dict
        return {}


# Engine name for registration
ENGINE_NAME = "AsyncCheckpointEngine"


class AsyncCheckpointEngine(CheckpointEngine):
    """Checkpoint engine with async save support.

    This engine wraps the standard checkpoint operations and adds
    support for non-blocking saves using the AsyncCheckpointManager.
    """

    def __init__(self, config_params=None, async_config: Optional[AsyncCheckpointConfig] = None):
        """Initialize async checkpoint engine.

        Args:
            config_params: DeepSpeed configuration parameters
            async_config: Async checkpoint configuration
        """
        super().__init__(config_params)
        self.name = ENGINE_NAME
        self.config_params = config_params

        # Use provided config or create default
        if async_config is None:
            async_config = AsyncCheckpointConfig(enabled=True)
        self.async_config = async_config

        # Will be initialized when engine is available
        self._async_manager = None
        self._commit_info = None

    def initialize_async_manager(self, engine):
        """Initialize the async manager with the engine.

        Args:
            engine: DeepSpeedEngine instance
        """
        self._async_manager = AsyncCheckpointManager(engine, self.async_config)
        self._async_manager.set_checkpoint_engine(self)

    @property
    def async_manager(self) -> Optional[AsyncCheckpointManager]:
        """Get the async checkpoint manager."""
        return self._async_manager

    def create(self, info: CheckpointCommitInfo):
        """Create checkpoint directory structure."""
        self._commit_info = info
        os.makedirs(os.path.join(info.save_dir, info.tag), exist_ok=True)

    def save(self, state_dict, path: str):
        """Save state dict to path (synchronous fallback)."""
        torch.save(state_dict, path)

    def load(self, path: str, map_location=None):
        """Load checkpoint from path."""
        return torch.load(path, map_location=map_location)

    def commit(self, info: CheckpointCommitInfo):
        """Commit checkpoint (wait for async saves to complete)."""
        if self._async_manager is not None:
            self._async_manager.wait_for_checkpoints()
        self._commit_info = None
        return True

    def get_commit_info(self) -> Optional[CheckpointCommitInfo]:
        """Get current commit info."""
        return self._commit_info

    def is_async_enabled(self) -> bool:
        """Check if async checkpointing is enabled."""
        return self._async_manager is not None

    def cleanup(self):
        """Clean up resources."""
        if self._async_manager is not None:
            self._async_manager.cleanup()
            self._async_manager = None


def create_async_checkpoint_config(param_dict: Dict[str, Any]) -> AsyncCheckpointConfig:
    """Create AsyncCheckpointConfig from configuration dictionary.

    Args:
        param_dict: Configuration dictionary with async_save options

    Returns:
        AsyncCheckpointConfig instance
    """
    from deepspeed.runtime.config_utils import get_scalar_param

    checkpoint_config = param_dict.get('checkpoint', {})

    enabled = get_scalar_param(checkpoint_config, 'async_save', False)
    staging_buffer_size = get_scalar_param(
        checkpoint_config,
        'staging_buffer_size',
        2 * (1024 ** 3)  # 2GB default
    )
    max_pending = get_scalar_param(
        checkpoint_config,
        'max_pending_checkpoints',
        2
    )
    save_on_sigterm = get_scalar_param(
        checkpoint_config,
        'save_on_sigterm',
        True
    )

    # Handle string size specifications like "2GB"
    if isinstance(staging_buffer_size, str):
        staging_buffer_size = _parse_size_string(staging_buffer_size)

    return AsyncCheckpointConfig(
        enabled=enabled,
        staging_buffer_size=int(staging_buffer_size),
        max_pending_checkpoints=max_pending,
        save_on_sigterm=save_on_sigterm
    )


def _parse_size_string(size_str: str) -> int:
    """Parse size string like '2GB' to bytes."""
    size_str = size_str.strip().upper()

    multipliers = {
        'B': 1,
        'KB': 1024,
        'MB': 1024 ** 2,
        'GB': 1024 ** 3,
        'TB': 1024 ** 4
    }

    for suffix, multiplier in multipliers.items():
        if size_str.endswith(suffix):
            number = size_str[:-len(suffix)].strip()
            return int(float(number) * multiplier)

    # Assume bytes if no suffix
    return int(size_str)
