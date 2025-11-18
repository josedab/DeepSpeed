# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

"""
Engine initializer module for DeepSpeed engine modularization.

This module handles all initialization phases for the DeepSpeed engine including:
- Distributed environment configuration
- Model setup and wrapping
- Optimizer and scheduler configuration
- FP16/BF16/AMP setup
- ZeRO optimization configuration
- Monitoring and profiling setup
- Data loading configuration
"""

import os
import torch
from torch.nn.modules import Module
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from typing import Callable, Dict, Union, Iterable, List, Any, Optional

import deepspeed
from deepspeed import comm as dist
from deepspeed.runtime.utils import see_memory_usage, DummyOptim
from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
from deepspeed.runtime.zero.parameter_offload import DeepSpeedZeRoOffload
from deepspeed.runtime.zero.config import ZeroStageEnum

from deepspeed.runtime.dataloader import DeepSpeedDataLoader
from deepspeed.runtime.constants import (
    ROUTE_TRAIN, ROUTE_PREDICT, ROUTE_EVAL,
    PLD_THETA, PLD_GAMMA
)
from deepspeed.runtime.data_pipeline.constants import (
    DATA_SAMPLING, DATA_ROUTING, DATA_SAMPLING_ENABLED, CURRICULUM_LEARNING,
    CURRICULUM_LEARNING_ENABLED, DATA_SAMPLING_NUM_WORKERS, RANDOM_LTD,
    RANDOM_LTD_ENABLED, RANDOM_LTD_LAYER_ID, RANDOM_LTD_LAYER_NUM,
    RANDOM_LTD_LAYER_TOKEN_LR_SCHEDULE, RANDOM_LTD_LAYER_TOKEN_LR_ENABLED,
    RANDOM_LTD_GLOBAL_BATCH_SIZE, RANDOM_LTD_MICRO_BATCH_SIZE, DATA_EFFICIENCY,
    DATA_PARALLEL_GROUP, GLOBAL_RANK, GRADIENT_ACCUMULATION_STEPS
)
from deepspeed.runtime.data_pipeline.curriculum_scheduler import CurriculumScheduler
from deepspeed.runtime.data_pipeline.data_routing.scheduler import RandomLTDScheduler
from deepspeed.runtime.checkpoint_engine import create_checkpoint_engine

from deepspeed.runtime.progressive_layer_drop import ProgressiveLayerDrop
from deepspeed.runtime.eigenvalue import Eigenvalue

from deepspeed.linear.optimized_linear import LoRAOptimizedLinear
from deepspeed.module_inject.layers import configure_tensor_parallel_runtime

from deepspeed.utils import groups
from deepspeed.utils import logger, log_dist
from deepspeed.utils.z3_leaf_module import apply_zero_leaf_module_config
from deepspeed.utils.timer import NoopTimer, ThroughputTimer, SynchronizedWallClockTimer
from deepspeed.utils.debug import debug_extract_module_and_param_names

from deepspeed.monitor.monitor import MonitorMaster
from deepspeed.profiling.flops_profiler.profiler import FlopsProfiler
from deepspeed.accelerator import get_accelerator

from deepspeed.runtime.torch_autocast import init_autocast_params
from deepspeed.runtime.zenflow.engine import (
    configure_zenflow, zenflow_step, is_zenflow_update_boundary, sync_zenflow_optimizer_lr
)
from deepspeed.compression import compression_scheduler

from ..pipe.module import PipelineModule
from ...moe.sharded_moe import TopKGate, MOELayer
from ...moe.layer import MoE
from ...moe.utils import is_moe_param

from deepspeed.runtime.engine.monitoring import EngineTimers


class EngineInitializer:
    """
    Handles all initialization phases for the DeepSpeed engine.

    This class encapsulates the complex initialization logic required to set up
    a DeepSpeed engine for distributed training. It manages:
    - Distributed environment configuration
    - Model setup with proper wrapping for mixed precision
    - Optimizer and learning rate scheduler configuration
    - ZeRO optimization stages
    - Monitoring, profiling, and timing setup
    - Data loading configuration
    - Curriculum learning and random LTD setup
    """

    def __init__(self, engine):
        """
        Initialize the EngineInitializer.

        Args:
            engine: The DeepSpeed engine instance to initialize.
        """
        self.engine = engine

    def initialize(self,
                   args,
                   model,
                   optimizer=None,
                   model_parameters=None,
                   training_data=None,
                   lr_scheduler=None,
                   mpu=None,
                   dist_init_required=None,
                   collate_fn=None):
        """
        Run all initialization phases in order.

        This is the main entry point for engine initialization. It executes
        all initialization phases in the correct order to properly set up
        the DeepSpeed engine.

        Args:
            args: Command line arguments or argument namespace.
            model: The model to be trained.
            optimizer: Optional client-provided optimizer or callable.
            model_parameters: Optional model parameters for the optimizer.
            training_data: Optional training dataset.
            lr_scheduler: Optional learning rate scheduler or callable.
            mpu: Optional model parallel unit for tensor/pipeline parallelism.
            dist_init_required: Optional flag for distributed initialization requirement.
            collate_fn: Optional collate function for data loading.
        """
        # Store client-provided objects
        self.engine.client_optimizer = optimizer
        self.engine.client_lr_scheduler = lr_scheduler
        self.engine.training_data = training_data
        self.engine.collate_fn = collate_fn
        self.engine.mpu = mpu

        # Debug extraction
        debug_extract_module_and_param_names(model)

        # Mesh device configuration
        if self.engine.mesh_device:
            groups.mesh_device = self.engine.mesh_device

        # Phase 1: Argument validation and configuration
        self._do_args_sanity_check(args)
        self._configure_with_arguments(args, mpu)
        self._do_sanity_check()

        # Phase 2: Tensor parallelism configuration
        if self.engine.autotp_size() > 1:
            self._configure_tensor_parallel(model, self.engine.tensor_parallel_config())

        see_memory_usage("DeepSpeed Engine: After args sanity test", force=self.engine.memory_breakdown())

        # Elasticity check
        if mpu is not None:
            if self.engine.elasticity_enabled():
                if not self.engine.is_elastic_model_parallel_supported():
                    assert not self.engine.elasticity_enabled(), (
                        "Elasticity is not currently supported with model parallelism."
                    )

        # Phase 3: Distributed variables setup
        self._set_distributed_vars(args)

        # Configure distributed communication
        dist.configure(self.engine._config)

        # Phase 4: Monitoring setup
        self._configure_monitoring()

        see_memory_usage(
            "DeepSpeed Engine: Before configure distributed model",
            force=self.engine.memory_breakdown(),
        )

        # Pipeline parallelism detection
        self.engine.pipeline_parallelism = isinstance(model, PipelineModule)
        self.engine._deepcompile_active = False

        # Phase 5: Distributed model configuration
        self._configure_distributed_model(model)

        # Create forward hooks for potential DeepCompile
        self.engine.module_forward_pre_hook = self.engine._create_module_forward_pre_hook()
        self.engine.module_forward_post_hook = self.engine._create_module_forward_post_hook()

        # Store param names for checkpoint reconstruction
        self.engine.param_names = {param: name for name, param in model.named_parameters()}

        # Get model parameters info
        self._get_model_parameters()

        see_memory_usage("DeepSpeed Engine: After configure distributed model")

        # Phase 6: Wall clock timers configuration
        self._configure_wall_clock_breakdown()

        log_dist(f"DeepSpeed Flops Profiler Enabled: {self.engine.flops_profiler_enabled()}", ranks=[0])

        # Flops profiler setup
        if self.engine.flops_profiler_enabled():
            self.engine.flops_profiler = FlopsProfiler(
                self.engine.module,
                self.engine,
                self.engine.flops_profiler_recompute_fwd_factor()
            )

        # Phase 7: Data loader configuration
        self._configure_data_loader(training_data, collate_fn)

        # Phase 8: Torch autocast configuration
        self._configure_torch_autocast()

        # Phase 9: ZenFlow configuration
        self._configure_zenflow()

        # Phase 10: Optimizer and scheduler configuration
        has_optimizer = optimizer or self.engine.optimizer_name()

        # Get model parameters
        if model_parameters is None:
            model_parameters = self.engine.module.parameters()
        if not isinstance(model_parameters, list):
            model_parameters = list(model_parameters)

        if has_optimizer:
            self._configure_optimizer(optimizer, model_parameters)
            self._configure_lr_scheduler(lr_scheduler)
            self.engine._report_progress(0)
        elif self.engine.zero_optimization():
            self.engine.optimizer = self.engine._configure_zero_optimizer(optimizer=None)
        elif self.engine.bfloat16_enabled():
            self.engine.optimizer = self.engine._configure_bf16_optimizer(optimizer=None)

        # Hook optimizer for snip_momentum pruning
        if hasattr(model, 'pruners'):
            from deepspeed.compression.helper import rewrite_optimizer_step
            self.engine.optimizer.pruners = model.pruners
            rewrite_optimizer_step(self.engine.optimizer)

        # Sparse tensor bookkeeping
        self._configure_sparse_tensors()

        # Optimized linear offload setup
        self._optimized_linear_offload_setup()

        # Phase 11: Checkpointing configuration
        self._configure_checkpointing(dist_init_required)

        # Phase 12: Eigenvalue configuration
        if self.engine.eigenvalue_enabled():
            self.engine.eigenvalue = self._configure_eigenvalue()

        # Phase 13: Progressive layer drop configuration
        if self.engine.pld_enabled():
            self.engine.progressive_layer_drop = self._configure_progressive_layer_drop()

        # Phase 14: Curriculum learning configuration
        self._configure_curriculum_learning()

        # Phase 15: Random LTD configuration
        self._configure_random_ltd()

        # Phase 16: Engine timers configuration
        self._configure_engine_timers()

        # Print configuration
        if self.engine.global_rank == 0:
            self.engine._config.print("DeepSpeedEngine configuration")
            if self.engine.dump_state():
                from deepspeed.utils.logging import print_configuration
                print_configuration(self.engine, "DeepSpeedEngine")

    def _do_args_sanity_check(self, args):
        """
        Validate command line arguments.

        Ensures that required environment variables are set and that
        local rank configuration is consistent.

        Args:
            args: Command line arguments or argument namespace.

        Raises:
            AssertionError: If LOCAL_RANK environment variable is not set
                or if there's a mismatch between args.local_rank and env variable.
        """
        assert "LOCAL_RANK" in os.environ or "OMPI_COMM_WORLD_LOCAL_RANK" in os.environ, (
            "DeepSpeed requires the LOCAL_RANK environment variable, it is set by the deepspeed launcher, "
            "deepspeed.init_distributed, or the torch's launcher. If using a different launcher please "
            "ensure LOCAL_RANK is set prior to initializing deepspeed."
        )

        if hasattr(args, 'local_rank') and args.local_rank is not None:
            assert isinstance(args.local_rank, int), (
                f"args.local_rank of {args.local_rank} is an unknown type {type(args.local_rank)}"
            )
            if args.local_rank >= 0:
                env_local_rank = int(os.environ.get("LOCAL_RANK"))
                assert env_local_rank == args.local_rank, (
                    f"Mismatch in local rank setting, args.local_rank={args.local_rank} "
                    f"but env['LOCAL_RANK']={env_local_rank}."
                )

    def _configure_with_arguments(self, args, mpu):
        """
        Configure the engine based on command line arguments.

        Sets up the local rank from environment variables and ensures
        consistency with provided arguments.

        Args:
            args: Command line arguments or argument namespace.
            mpu: Model parallel unit (unused in this method but maintained for API consistency).
        """
        if "OMPI_COMM_WORLD_LOCAL_RANK" in os.environ:
            ompi_local_rank = os.environ.get("OMPI_COMM_WORLD_LOCAL_RANK")
            local_rank = os.environ.get('LOCAL_RANK', ompi_local_rank)
            assert ompi_local_rank == local_rank, (
                f"LOCAL_RANK ({local_rank}) != OMPI_COMM_WORLD_LOCAL_RANK ({ompi_local_rank}), "
                "not sure how to proceed as we're seeing conflicting local rank info."
            )
            os.environ['LOCAL_RANK'] = local_rank

        self.engine.local_rank = int(os.environ['LOCAL_RANK'])
        if hasattr(args, 'local_rank'):
            args.local_rank = self.engine.local_rank

    def _do_sanity_check(self):
        """
        Perform general sanity checks on the configuration.

        Validates that:
        - FP16/BF16 is supported on the device
        - Optimizer configuration is valid
        - LR scheduler configuration is consistent with optimizer

        Raises:
            ValueError: If data type is not supported on the device.
            AssertionError: If optimizer or scheduler configuration is invalid.
        """
        if self.engine.fp16_enabled() and not get_accelerator().is_fp16_supported():
            raise ValueError("Type fp16 is not supported on your device.")

        if self.engine.bfloat16_enabled() and not get_accelerator().is_bf16_supported():
            raise ValueError("Type bf16 is not supported on your device.")

        expected_optim_types = self._supported_optims()
        expected_optim_types += [type(None), Callable]
        assert isinstance(self.engine.client_optimizer, tuple(expected_optim_types)), (
            f'Client Optimizer is of unexpected type {type(self.engine.client_optimizer)}'
        )

        if not self.engine.client_optimizer:
            if self.engine.optimizer_name() is not None:
                assert self._is_supported_optimizer(self.engine.optimizer_name()), (
                    f"{self.engine.optimizer_name()} is not a supported DeepSpeed Optimizer"
                )

        from deepspeed.runtime.config import LAMB_OPTIMIZER, ONEBIT_LAMB_OPTIMIZER
        if self.engine.optimizer_name() in [LAMB_OPTIMIZER, ONEBIT_LAMB_OPTIMIZER]:
            assert self.engine.dynamic_loss_scale(), (
                f"DeepSpeed {self.engine.optimizer_name()} optimizer requires dynamic loss scaling"
            )

        # Detect invalid combinations of client optimizer and client scheduler
        if isinstance(self.engine.client_lr_scheduler, _LRScheduler):
            assert isinstance(self.engine.client_optimizer, Optimizer), (
                f'Client Optimizer (type = {type(self.engine.client_optimizer)}) is not instantiated '
                f'but Client LR Scheduler is instantiated'
            )

    def _set_distributed_vars(self, args):
        """
        Set distributed training variables.

        Configures world size, global rank, and device based on
        the distributed environment.

        Args:
            args: Command line arguments containing optional device_rank.
        """
        device_rank = args.device_rank if args is not None and hasattr(args, 'device_rank') else self.engine.local_rank
        if device_rank >= 0:
            get_accelerator().set_device(device_rank)
            self.engine.device = torch.device(get_accelerator().device_name(device_rank))
            self.engine.world_size = dist.get_world_size()
            self.engine.global_rank = dist.get_rank()
        else:
            self.engine.world_size = 1
            self.engine.global_rank = 0
            self.engine.device = get_accelerator().device()

    def _configure_distributed_model(self, model):
        """
        Set up model for distributed training.

        Configures the model with:
        - Proper data type (FP16/BF16/FP32)
        - Device placement
        - MoE layer detection
        - Parallel group setup
        - Model broadcasting

        Args:
            model: The model to configure for distributed training.
        """
        # Register client model
        self._set_client_model(model)

        # Apply ZeRO leaf module configuration
        apply_zero_leaf_module_config(
            self.engine.module,
            getattr(self.engine._config.zero_config, "leaf_module", None)
        )

        # Check if model was initialized with ZeRO
        is_zero_init_model = self.engine.zero_optimization_partition_weights() and any(
            [hasattr(param, "ds_id") for param in self.engine.module.parameters()]
        )

        # Set model data type
        if self.engine.fp16_enabled():
            if is_zero_init_model:
                self._check_params(self.engine.module, torch.half)
            self.engine.module.half()
        elif self.engine.bfloat16_enabled():
            if is_zero_init_model:
                self._check_params(self.engine.module, torch.bfloat16)
            self.engine.module.bfloat16()
        else:
            self._check_params(self.engine.module, torch.float)

        # Move model to device
        if not (self.engine.dont_change_device or is_zero_init_model):
            self.engine.module.to(self.engine.device)

        # MoE layer detection
        for _, module in self.engine.module.named_modules():
            if isinstance(module, MoE):
                self.engine.has_moe_layers = True
                self.engine.num_experts.append(module.num_experts)

        if self.engine.has_moe_layers:
            for _, module in self.engine.module.named_modules():
                if isinstance(module, TopKGate):
                    self.engine.gate_modules.append(module)
                    if self.engine.wall_clock_breakdown():
                        module.wall_clock_breakdown = True
                if isinstance(module, MOELayer):
                    self.engine.moe_layers.append(module)
                    if self.engine.wall_clock_breakdown():
                        module.wall_clock_breakdown = True

        # Pass mpu to groups
        if self.engine.mpu is not None:
            groups.mpu = self.engine.mpu

        # Set deepspeed parallelism spec for the model
        for _, module in self.engine.module.named_modules():
            if hasattr(module, 'set_deepspeed_parallelism'):
                module.set_deepspeed_parallelism(self.engine._config.use_data_before_expert_parallel_)

        # Query parallel groups
        self._setup_parallel_groups()

        # Print distributed groups summary
        if dist.get_rank() == 0:
            summary = "********** distributed groups summary **********\n"
            summary += f"\t {self.engine.dp_world_size=}\n"
            summary += f"\t {self.engine.mp_world_size=}\n"
            summary += f"\t {self.engine.seq_dp_world_size=}\n"
            summary += f"\t {self.engine.sequence_parallel_size=}\n"
            summary += "***********************************************"
            logger.info(summary)

        # Broadcast model
        if not (self.engine.amp_enabled() or is_zero_init_model):
            self._broadcast_model()

    def _configure_tensor_parallel(self, model, tp_config):
        """
        Configure tensor parallelism for the model.

        Sets up tensor parallel states and runtime configuration.

        Args:
            model: The model to configure.
            tp_config: Tensor parallelism configuration.
        """
        self._configure_tensor_parallel_states(model)
        configure_tensor_parallel_runtime(tp_config)

    def _configure_tensor_parallel_states(self, model):
        """
        Configure tensor parallel states for the model.

        Sets up tensor parallel groups, initializes the TP mesh,
        and registers hooks for dataloader input consistency.

        Args:
            model: The model to configure.
        """
        self._set_client_model(model)

        # Compatibility check
        assert self.engine.zero_optimization_stage() <= 2, (
            "Currently, the compatibility between 'autotp' and 'zero_stage = 3' has not been validated"
        )

        self.engine.mpu = groups
        self.engine.mpu._init_tp_mesh_device(tensor_model_parallel_size=self.engine.autotp_size())
        self.engine.first_dataloader_check = None

    def _configure_optimizer(self, client_optimizer, model_parameters):
        """
        Set up optimizer for training.

        Configures the optimizer based on client-provided optimizer or
        DeepSpeed configuration. Wraps with appropriate optimizer wrappers
        (FP16, BF16, ZeRO).

        Args:
            client_optimizer: User-provided optimizer, callable, or None.
            model_parameters: Model parameters to optimize.
        """
        # Delegate to engine's existing optimizer configuration
        self.engine._configure_optimizer(client_optimizer, model_parameters)

    def _configure_lr_scheduler(self, client_lr_scheduler=None):
        """
        Set up learning rate scheduler.

        Creates and configures the learning rate scheduler based on
        client-provided scheduler or DeepSpeed configuration.

        Args:
            client_lr_scheduler: Optional user-provided scheduler or callable.
        """
        # Delegate to engine's existing scheduler configuration
        self.engine._configure_lr_scheduler()

    def _configure_checkpointing(self, dist_init_required=None):
        """
        Set up checkpointing configuration.

        Configures the checkpoint engine and determines which ranks
        should save checkpoints.

        Args:
            dist_init_required: Optional flag for distributed initialization requirement.
        """
        self.engine.save_non_zero_checkpoint = False
        self.engine.save_zero_checkpoint = False

        if not isinstance(self.engine.optimizer, DeepSpeedZeRoOffload):
            # Enable optimization to parallelize checkpointing of DP state
            optimize_dp_state = not self.engine.zero_optimization_partition_weights()
            self.engine.checkpoint_engine = create_checkpoint_engine(
                config_params=self.engine._config,
                groups=groups,
                zero_stage=self.engine.zero_optimization_stage(),
                has_moe_layers=self.engine.has_moe_layers,
                optimize_dp_state=optimize_dp_state
            )

            dp_rank = groups._get_sequence_data_parallel_rank()
            rank = self.engine.local_rank if self.engine.use_node_local_storage() else dp_rank

            # Determine if this data parallel process needs to store the model checkpoint
            if (self.engine.checkpoint_engine.is_data_parallel_writer(rank)
                or (self.engine.zero_optimization_partition_weights()
                    and self.engine.is_first_weights_partition_group())):
                self.engine.save_non_zero_checkpoint = True

            if hasattr(self.engine.optimizer, 'dp_process_group'):
                param_rank = dist.get_rank(group=self.engine.optimizer.dp_process_group)
                # Only the first parameter parallel process needs to store the
                # optimizer state checkpoints for zero
                self.engine.save_zero_checkpoint = param_rank == dp_rank

    def _configure_wall_clock_breakdown(self):
        """
        Set up wall clock timing for performance profiling.

        Creates synchronized wall clock timers and throughput timer
        for tracking training performance.
        """
        self.engine.timers = SynchronizedWallClockTimer()
        self.engine.tput_timer = ThroughputTimer(
            self.engine._config.timers_config,
            batch_size=self.engine.train_batch_size(),
            steps_per_output=self.engine.steps_per_print(),
            monitor_memory=False
        )

    def _configure_eigenvalue(self):
        """
        Set up eigenvalue computation.

        Creates an Eigenvalue instance for eigenvalue-based
        learning rate tuning.

        Returns:
            Eigenvalue: Configured eigenvalue computation instance.
        """
        eigenvalue = Eigenvalue(
            verbose=self.engine.eigenvalue_verbose(),
            max_iter=self.engine.eigenvalue_max_iter(),
            tol=self.engine.eigenvalue_tol(),
            stability=self.engine.eigenvalue_stability(),
            gas_boundary_resolution=self.engine.eigenvalue_gas_boundary_resolution(),
            layer_name=self.engine.eigenvalue_layer_name(),
            layer_num=self.engine.eigenvalue_layer_num(),
        )
        return eigenvalue

    def _configure_progressive_layer_drop(self):
        """
        Set up progressive layer drop (PLD).

        Creates a ProgressiveLayerDrop instance for dynamic
        layer dropping during training.

        Returns:
            ProgressiveLayerDrop: Configured PLD instance.
        """
        pld = ProgressiveLayerDrop(
            theta=self.engine.pld_theta(),
            gamma=self.engine.pld_gamma()
        )
        return pld

    def _configure_data_loader(self, training_data, collate_fn):
        """
        Set up data loading for training.

        Creates the training dataloader if training data is provided.

        Args:
            training_data: Training dataset.
            collate_fn: Collate function for data loading.
        """
        if training_data:
            self.engine.training_dataloader = self.engine.deepspeed_io(training_data)
        else:
            self.engine.training_dataloader = None

    def _configure_curriculum_learning(self):
        """
        Set up curriculum learning.

        Configures the curriculum scheduler if legacy curriculum
        learning is enabled.
        """
        if self.engine.curriculum_enabled_legacy():
            self.engine.curriculum_scheduler_legacy = CurriculumScheduler(
                self.engine.curriculum_params_legacy()
            )

    def _configure_random_ltd(self):
        """
        Set up random layer token drop (LTD).

        Configures the random LTD scheduler for dynamic token dropping
        during training.
        """
        if self.engine.random_ltd_enabled():
            random_ltd_config = self.engine.random_ltd_config()
            random_ltd_config[RANDOM_LTD_GLOBAL_BATCH_SIZE] = self.engine.train_batch_size()
            random_ltd_config[RANDOM_LTD_MICRO_BATCH_SIZE] = self.engine.train_micro_batch_size_per_gpu()
            self.engine.random_ltd_scheduler = RandomLTDScheduler(random_ltd_config)

    def _module_wrapper_for_model(self, model):
        """
        Wrap model appropriately for distributed training.

        This method can be extended to add custom wrappers around the model
        for specific training scenarios.

        Args:
            model: The model to wrap.

        Returns:
            Module: The wrapped model.
        """
        # Default implementation returns the model unchanged
        # Subclasses can override for custom wrapping behavior
        return model

    def _configure_monitoring(self):
        """
        Set up monitoring and metrics collection.

        Creates the MonitorMaster for tracking training metrics.
        """
        self.engine.monitor = MonitorMaster(self.engine._config.monitor_config)

    def _configure_torch_autocast(self):
        """
        Configure torch autocast for automatic mixed precision.

        Sets up grad scaler for FP16 autocast when ZeRO is not used.
        """
        self.engine.torch_autocast_z0_gradscaler = None
        if self.engine.torch_autocast_enabled():
            init_autocast_params(
                self.engine,
                self.engine.torch_autocast_dtype(),
                self.engine.torch_autocast_lower_precision_safe_modules()
            )
            if (not self.engine.zero_optimization()
                and self.engine.torch_autocast_dtype() == torch.float16):
                self.engine.torch_autocast_z0_gradscaler = torch.amp.GradScaler(
                    device=get_accelerator().device_name()
                )

    def _configure_zenflow(self):
        """
        Configure ZenFlow optimization.

        Sets up ZenFlow lambdas for optimized training flow.
        """
        self.engine._configure_zenflow = lambda: configure_zenflow(self.engine)
        self.engine._is_zenflow_update_boundary = lambda: is_zenflow_update_boundary(self.engine)
        self.engine._zenflow_step = lambda lr_kwargs: zenflow_step(self.engine, lr_kwargs)
        self.engine._sync_zenflow_optimizer_lr = lambda: sync_zenflow_optimizer_lr(self.engine)
        self.engine._configure_zenflow()

    def _configure_sparse_tensors(self):
        """
        Configure sparse tensor handling for embeddings.

        Sets up bookkeeping for modules that should use sparse gradients.
        """
        self.engine.sparse_tensor_module_names = set()
        for name, module in self.engine.module.named_modules():
            if isinstance(module, (torch.nn.Embedding, torch.nn.EmbeddingBag)):
                if self.engine.sparse_gradients_enabled():
                    self.engine.sparse_tensor_module_names.add(name + ".weight")
                    logger.info(f"Will convert {name} to sparse tensor during training")

    def _configure_engine_timers(self):
        """
        Configure engine-level timers for performance tracking.

        Creates EngineTimers instance with micro and global timers.
        """
        self.engine.engine_timers = EngineTimers(
            enable_micro_timers=self.engine.wall_clock_breakdown(),
            enable_global_timers=(
                self.engine.wall_clock_breakdown()
                or self.engine.flops_profiler_enabled()
            )
        )

    def _get_model_parameters(self):
        """
        Get model parameters and compute autotuning info if enabled.

        Calculates total and trainable parameter counts for autotuning.
        """
        if self.engine.autotuning_profile_model_info():
            self.engine.autotuning_model_info = {}
            num_params = 0
            trainable_num_params = 0

            for p in self.engine.module.parameters():
                n = 0
                if hasattr(p, "ds_tensor"):  # partitioned in zero 3
                    n += p.ds_numel
                else:
                    n += p.numel()
                num_params += n
                if p.requires_grad:
                    trainable_num_params += n

            if self.engine.global_rank == 0:
                self.engine.autotuning_model_info["num_params"] = num_params * self.engine.mp_world_size
                self.engine.autotuning_model_info["trainable_num_params"] = (
                    trainable_num_params * self.engine.mp_world_size
                )

            logger.info(f"model parameter = {num_params}")

    def _optimized_linear_offload_setup(self):
        """
        Set up optimized linear layer offloading for LoRA.

        Configures base weight sharding and offloading for
        LoRAOptimizedLinear layers.
        """
        self.engine.optimized_linear_base_weight_sharding = False
        self.engine.optimized_linear_lora_enabled = False
        offload_ratio = None

        for _, module in self.engine.module.named_modules():
            if isinstance(module, LoRAOptimizedLinear):
                self.engine.optimized_linear_lora_enabled = True
                if offload_ratio is not None:
                    assert offload_ratio == module.lora_config.offload_ratio, (
                        "all lora_config offload ratios should be the same across the model"
                    )
                offload_ratio = module.lora_config.offload_ratio
                if module.zero_shards > 1:
                    self.engine.optimized_linear_base_weight_sharding = True

        if offload_ratio is None:
            return

        total_params = 0
        for _, p in self.engine.module.named_parameters():
            if hasattr(p, 'ds_optim_param'):
                total_params += p.numel()

        offload_limit = total_params * offload_ratio
        logger.info(f'offloading {offload_ratio*100}% of eligible params, specifically {offload_limit} params')

        total_offloaded = 0
        for _, p in self.engine.module.named_parameters():
            if hasattr(p, 'ds_optim_param'):
                if total_offloaded < offload_limit:
                    total_offloaded += p.numel()
                    p.ds_offload = True
                    p.offload()
                else:
                    p.ds_offload = False

    # ========== Private Helper Methods ==========

    def _set_client_model(self, model):
        """
        Register client model in engine's _modules.

        Args:
            model: The model to register.
        """
        modules = self.engine.__dict__.get('_modules')
        modules['module'] = model
        self.engine.__dict__['module'] = model

    def _check_params(self, model, dtype):
        """
        Check model parameters for type consistency.

        Args:
            model: The model to check.
            dtype: Expected data type.
        """
        # Placeholder for param checking logic
        pass

    def _setup_parallel_groups(self):
        """
        Set up all parallel group references on the engine.
        """
        self.engine.local_all_to_all_group = None
        if self.engine.zero_quantized_gradients():
            message = (
                "Using LoCo quantized gradients"
                if self.engine.zeropp_loco_param()
                else "Using quantized gradients"
            )
            log_dist(message, ranks=[0])
            self.engine.local_all_to_all_group = groups._get_local_all_to_all_group()

        self.engine.data_parallel_group = groups._get_data_parallel_group()
        self.engine.dp_world_size = groups._get_data_parallel_world_size()
        self.engine.seq_data_parallel_group = groups._get_sequence_data_parallel_group()
        self.engine.seq_dp_world_size = groups._get_sequence_data_parallel_world_size()
        self.engine.mp_world_size = groups._get_model_parallel_world_size()
        self.engine.expert_parallel_group = groups._get_expert_parallel_group_dict()
        self.engine.expert_data_parallel_group = groups._get_expert_data_parallel_group_dict()
        self.engine.sequence_parallel_size = groups._get_sequence_parallel_world_size()

        if self.engine.sequence_parallel_size > 1:
            self.engine.communication_data_type = self.engine._config.seq_parallel_communication_data_type
            self.engine.seq_parallel_group = groups._get_sequence_parallel_group()

    def _broadcast_model(self):
        """
        Broadcast model parameters for distributed training.

        Ensures all ranks have the same initial model weights.
        """
        def is_replicated(p):
            if hasattr(p, "ds_status") and p.ds_status is not ZeroParamStatus.AVAILABLE:
                return False
            elif hasattr(p, 'ds_optim_param'):
                # do not broadcast OptimizedLinear parameters
                return False
            return True

        for n, p in self.engine.module.named_parameters():
            if is_moe_param(p):
                if torch.is_tensor(p) and is_replicated(p):
                    dist.broadcast(
                        p.data,
                        groups._get_expert_broadcast_src_rank(p.group_name),
                        group=self.engine.expert_data_parallel_group[p.group_name]
                    )
            else:
                if torch.is_tensor(p) and is_replicated(p):
                    dist.broadcast(
                        p.data,
                        groups._get_broadcast_src_rank(),
                        group=self.engine.seq_data_parallel_group
                    )

    def _supported_optims(self):
        """
        Get list of supported optimizer types.

        Returns:
            list: List of supported optimizer base types.
        """
        FairseqOptimizer = None
        try:
            from fairseq.optim.fairseq_optimizer import FairseqOptimizer
        except ImportError:
            pass

        expected_optim_types = [Optimizer]
        if FairseqOptimizer:
            expected_optim_types.append(FairseqOptimizer)
        return expected_optim_types

    def _is_supported_optimizer(self, optimizer_name):
        """
        Check if an optimizer name is supported.

        Args:
            optimizer_name: Name of the optimizer.

        Returns:
            bool: True if supported, False otherwise.
        """
        from deepspeed.runtime.config import DEEPSPEED_OPTIMIZERS
        return (
            optimizer_name in DEEPSPEED_OPTIMIZERS
            or getattr(torch.optim, optimizer_name, None) is not None
        )
