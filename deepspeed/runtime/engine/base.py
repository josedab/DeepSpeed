# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

"""
Base engine module for DeepSpeed engine modularization.

This module contains the core DeepSpeedEngineBase class that holds the engine state
and coordinates all the modular components.
"""

import os
import torch
from torch.nn.modules import Module
from typing import List

from deepspeed.accelerator import get_accelerator
from deepspeed.utils import logger, log_dist
from deepspeed.runtime.constants import PLD_THETA, PLD_GAMMA
from deepspeed.runtime.data_pipeline.constants import (
    DATA_SAMPLING, DATA_ROUTING, DATA_SAMPLING_ENABLED,
    CURRICULUM_LEARNING, CURRICULUM_LEARNING_ENABLED,
    RANDOM_LTD, RANDOM_LTD_ENABLED
)
from deepspeed.compression.constants import (
    WEIGHT_QUANTIZATION, SHARED_PARAMETERS,
    WEIGHT_QUANTIZE_IN_FORWARD_ENABLED,
    WEIGHT_QUANTIZE_ENABLED,
    WEIGHT_QUANTIZE_GROUPS,
    WEIGHT_QUANTIZE_FP16_MIXED_QUANTIZE,
    WEIGHT_QUANTIZE_CHANGE_RATIO,
    WEIGHT_QUANTIZE_TYPE,
    WEIGHT_QUANTIZE_ROUNDING,
    WEIGHT_QUANTIZE_VERBOSE,
    WEIGHT_QUANTIZE_KERNEL
)
from deepspeed.runtime.model_checkpointing.constants import (
    ValidationMode, CHECKPOINT_TAG_VALIDATION,
    CHECKPOINT_WRITER, CHECKPOINT_SERIALIZATION
)
from deepspeed.runtime.zero.config import ZeroStageEnum
from deepspeed.runtime.zero.offload_config import OffloadDeviceEnum
from deepspeed.runtime.config import DtypeEnum


class DeepSpeedEngineBase(Module):
    """
    Base class for DeepSpeed engine that holds engine state and coordinates modular components.

    This class contains:
    - All engine state variables
    - Property accessors for configuration values
    - References to modular components (initializer, trainer, checkpointer, etc.)

    The actual logic is implemented in the modular components, not in this class.
    """

    def __init__(self):
        super(DeepSpeedEngineBase, self).__init__()

        # =====================================================
        # Core State Variables
        # =====================================================

        # Device and distributed settings
        self.dont_change_device = False
        self.device = None
        self.world_size = 1
        self.global_rank = 0
        self.local_rank = 0
        self.dist_backend = get_accelerator().communication_backend_name()

        # Client-provided objects
        self.client_optimizer = None
        self.client_lr_scheduler = None
        self.training_data = None
        self.collate_fn = None
        self.mpu = None
        self.mesh_device = None

        # Configuration
        self.config = None
        self._config = None

        # Model and optimizer
        self.module = None
        self.optimizer = None
        self.basic_optimizer = None
        self.lr_scheduler = None

        # Training counters
        self.global_steps = 0
        self.global_samples = 0
        self.micro_steps = 0
        self.skipped_steps = 0

        # Gradient settings
        self.gradient_average = True
        self.warn_unscaled_loss = True
        self.enable_backward_allreduce = True
        self.inside_no_sync_ctxt = False
        self._global_grad_norm = None

        # Checkpoint related
        self.loaded_checkpoint_mp_world_size = None
        self.loaded_checkpoint_dp_world_size = None
        self.checkpoint_engine = None
        self.save_non_zero_checkpoint = False
        self.save_zero_checkpoint = False

        # Progressive layer drop and eigenvalue
        self.progressive_layer_drop = None
        self.eigenvalue = None
        self.block_eigenvalue = None

        # Gradient accumulation
        self.gas_boundary_ctr = 0
        self._is_gradient_accumulation_boundary = None
        self.scale_wrt_gas = None
        self.losses = None

        # MoE (Mixture of Experts) related
        self.has_moe_layers = False
        self.num_experts = []
        self.gate_modules = []
        self.moe_layers = []

        # Step tracking
        self._step_applied = False

        # Communication settings
        self.use_ds_comm = False  # False --> Use torch.dist, True --> Use ds.comm backend

        # Parallel groups
        self.all_to_all_group = None
        self.data_parallel_group = None
        self.local_all_to_all_group = None
        self.seq_data_parallel_group = None
        self.expert_parallel_group = None
        self.expert_data_parallel_group = None
        self.seq_parallel_group = None

        # World sizes
        self.dp_world_size = 1
        self.seq_dp_world_size = 1
        self.mp_world_size = 1
        self.sequence_parallel_size = 1

        # Pipeline parallelism
        self.pipeline_parallelism = False

        # Monitor
        self.monitor = None

        # Timers
        self.timers = None
        self.tput_timer = None
        self.engine_timers = None

        # Profiler
        self.flops_profiler = None

        # Data loading
        self.training_dataloader = None

        # Sparse tensor support
        self.sparse_tensor_module_names = set()

        # Autotuning
        self.autotuning_model_info = None

        # Curriculum and Random LTD
        self.curriculum_scheduler_legacy = None
        self.random_ltd_scheduler = None

        # Compression and quantization
        self.compression_scheduler = None
        self.quantizer = None

        # Torch autocast
        self.torch_autocast_z0_gradscaler = None

        # ZenFlow
        self.zenflow = False
        self.overlap_step = False
        self._configure_zenflow = None
        self._is_zenflow_update_boundary = None
        self._zenflow_step = None
        self._sync_zenflow_optimizer_lr = None

        # DeepCompile
        self._deepcompile_active = False
        self._is_compiled = False

        # Forward hooks
        self.module_forward_pre_hook = None
        self.module_forward_post_hook = None

        # Parameter names mapping
        self.param_names = {}

        # Flatten/unflatten utilities (set during initialization)
        self.flatten = None
        self.unflatten = None

        # Optimized linear settings
        self.optimized_linear_base_weight_sharding = False
        self.optimized_linear_lora_enabled = False

        # Tensor parallel check
        self.first_dataloader_check = None

        # =====================================================
        # Component References (for modular architecture)
        # =====================================================

        # These will hold references to the modular components
        self._initializer = None
        self._trainer = None
        self._checkpointer = None
        self._optimizer_wrapper = None
        self._gradient_handler = None
        self._data_manager = None
        self._monitoring = None

    # =====================================================
    # Checkpoint Configuration Accessors
    # =====================================================

    def checkpoint_serialization_enabled(self):
        return self._config.checkpoint_config[CHECKPOINT_SERIALIZATION]

    def checkpoint_writer_enabled(self):
        return self._config.checkpoint_config[CHECKPOINT_WRITER] is not None

    def checkpoint_tag_validation_enabled(self):
        return self._config.checkpoint_config[CHECKPOINT_TAG_VALIDATION] != ValidationMode.IGNORE

    def checkpoint_tag_validation_fail(self):
        return self._config.checkpoint_config[CHECKPOINT_TAG_VALIDATION] == ValidationMode.FAIL

    # =====================================================
    # Elasticity Configuration Accessors
    # =====================================================

    def elasticity_enabled(self):
        return self._config.elasticity_enabled

    def is_elastic_model_parallel_supported(self):
        if self.elasticity_enabled():
            if self._config.num_gpus_per_node % self._config.elastic_model_parallel_size == 0:
                return True
            else:
                return False

    # =====================================================
    # Progressive Layer Drop Configuration Accessors
    # =====================================================

    def pld_enabled(self):
        return self._config.pld_enabled

    def pld_params(self):
        return self._config.pld_params

    def pld_theta(self):
        return self.pld_params()[PLD_THETA]

    def pld_gamma(self):
        return self.pld_params()[PLD_GAMMA]

    # =====================================================
    # Eigenvalue Configuration Accessors
    # =====================================================

    def eigenvalue_enabled(self):
        return self._config.eigenvalue_enabled

    def eigenvalue_verbose(self):
        return self._config.eigenvalue_verbose

    def eigenvalue_max_iter(self):
        return self._config.eigenvalue_max_iter

    def eigenvalue_tol(self):
        return self._config.eigenvalue_tol

    def eigenvalue_stability(self):
        return self._config.eigenvalue_stability

    def eigenvalue_gas_boundary_resolution(self):
        return self._config.eigenvalue_gas_boundary_resolution

    def eigenvalue_layer_name(self):
        return self._config.eigenvalue_layer_name

    def eigenvalue_layer_num(self):
        return self._config.eigenvalue_layer_num

    # =====================================================
    # Curriculum Learning Configuration Accessors
    # =====================================================

    def curriculum_enabled_legacy(self):
        return self._config.curriculum_enabled_legacy

    def curriculum_params_legacy(self):
        return self._config.curriculum_params_legacy

    # =====================================================
    # Data Efficiency Configuration Accessors
    # =====================================================

    def data_efficiency_enabled(self):
        return self._config.data_efficiency_enabled

    def data_efficiency_config(self):
        return self._config.data_efficiency_config

    def data_sampling_enabled(self):
        return self._config.data_efficiency_config[DATA_SAMPLING][DATA_SAMPLING_ENABLED]

    def data_sampling_config(self):
        return self._config.data_efficiency_config[DATA_SAMPLING]

    def curriculum_learning_enabled(self):
        return self._config.data_efficiency_config[DATA_SAMPLING][CURRICULUM_LEARNING][CURRICULUM_LEARNING_ENABLED]

    def curriculum_learning_config(self):
        return self._config.data_efficiency_config[DATA_SAMPLING][CURRICULUM_LEARNING]

    def random_ltd_enabled(self):
        return self._config.data_efficiency_config[DATA_ROUTING][RANDOM_LTD][RANDOM_LTD_ENABLED]

    def random_ltd_config(self):
        return self._config.data_efficiency_config[DATA_ROUTING][RANDOM_LTD]

    # =====================================================
    # Wall Clock and Profiler Configuration Accessors
    # =====================================================

    def wall_clock_breakdown(self):
        return self._config.wall_clock_breakdown

    def flops_profiler_enabled(self):
        return self._config.flops_profiler_config.enabled or self.autotuning_enabled()

    def flops_profiler_recompute_fwd_factor(self):
        return self._config.flops_profiler_config.recompute_fwd_factor

    def flops_profiler_profile_step(self):
        step = self._config.flops_profiler_config.profile_step
        if self._config.autotuning_config.enabled:
            step = self.autotuning_start_profile_step()
        return step

    def flops_profiler_module_depth(self):
        return self._config.flops_profiler_config.module_depth

    def flops_profiler_top_modules(self):
        return self._config.flops_profiler_config.top_modules

    def flops_profiler_detailed(self):
        if self._config.autotuning_config.enabled:
            return False
        return self._config.flops_profiler_config.detailed

    def flops_profiler_output_file(self):
        return self._config.flops_profiler_config.output_file

    def memory_breakdown(self):
        return self._config.memory_breakdown

    # =====================================================
    # Autotuning Configuration Accessors
    # =====================================================

    def autotuning_enabled(self):
        return self._config.autotuning_config.enabled

    def autotuning_start_profile_step(self):
        return self._config.autotuning_config.start_profile_step

    def autotuning_end_profile_step(self):
        return self._config.autotuning_config.end_profile_step

    def autotuning_metric_path(self):
        path = self._config.autotuning_config.metric_path
        if not path:
            path = os.path.join(os.getcwd(), "autotuning_metric.json")
        return path

    def autotuning_model_info_path(self):
        path = self._config.autotuning_config.model_info_path
        if not path:
            path = os.path.join(os.getcwd(), "autotuning_model_info.json")
        return path

    def autotuning_metric(self):
        return self._config.autotuning_config.metric

    def autotuning_profile_model_info(self):
        return self.autotuning_enabled(
        ) and self._config.autotuning_config.model_info and self._config.autotuning_config.model_info.get(
            "profile", False)

    # =====================================================
    # Training Batch Configuration Accessors
    # =====================================================

    def sparse_gradients_enabled(self):
        return self._config.sparse_gradients_enabled

    def train_batch_size(self):
        return self._config.train_batch_size

    def train_micro_batch_size_per_gpu(self):
        return self._config.train_micro_batch_size_per_gpu

    def gradient_accumulation_steps(self):
        return self._config.gradient_accumulation_steps

    # =====================================================
    # Optimizer Configuration Accessors
    # =====================================================

    def optimizer_name(self):
        return (self.client_optimizer.__class__.__name__ if self.client_optimizer else self._config.optimizer_name)

    def optimizer_params(self):
        return self._config.optimizer_params

    def optimizer_legacy_fusion(self):
        return self._config.optimizer_legacy_fusion

    def scheduler_name(self):
        return self._config.scheduler_name

    def scheduler_params(self):
        return self._config.scheduler_params

    # =====================================================
    # Quantization Configuration Accessors
    # =====================================================

    def quantize_training(self):
        return (
            self._config.compression_config[WEIGHT_QUANTIZATION][SHARED_PARAMETERS]
            [WEIGHT_QUANTIZE_IN_FORWARD_ENABLED],
            self._config.compression_config[WEIGHT_QUANTIZATION][SHARED_PARAMETERS][WEIGHT_QUANTIZE_ENABLED],
            self._config.compression_config[WEIGHT_QUANTIZATION][SHARED_PARAMETERS][WEIGHT_QUANTIZE_GROUPS],
            self._config.compression_config[WEIGHT_QUANTIZATION][SHARED_PARAMETERS]
            [WEIGHT_QUANTIZE_FP16_MIXED_QUANTIZE],
            self._config.compression_config[WEIGHT_QUANTIZATION][SHARED_PARAMETERS][WEIGHT_QUANTIZE_CHANGE_RATIO],
            self._config.compression_config[WEIGHT_QUANTIZATION][SHARED_PARAMETERS][WEIGHT_QUANTIZE_TYPE],
            self._config.compression_config[WEIGHT_QUANTIZATION][SHARED_PARAMETERS][WEIGHT_QUANTIZE_ROUNDING],
            self._config.compression_config[WEIGHT_QUANTIZATION][SHARED_PARAMETERS][WEIGHT_QUANTIZE_VERBOSE],
            self._config.compression_config[WEIGHT_QUANTIZATION][SHARED_PARAMETERS][WEIGHT_QUANTIZE_KERNEL],
        )

    # =====================================================
    # ZeRO Optimization Configuration Accessors
    # =====================================================

    def zero_optimization(self):
        return self._config.zero_enabled

    def zero_allow_untested_optimizer(self):
        return self._config.zero_allow_untested_optimizer

    def zero_force_ds_cpu_optimizer(self):
        return self._config.zero_force_ds_cpu_optimizer

    def zero_reduce_scatter(self):
        return self._config.zero_config.reduce_scatter

    def zero_overlap_comm(self):
        return self._config.zero_config.overlap_comm

    def zero_offload_optimizer(self):
        return self._config.zero_config.offload_optimizer

    def zero_offload_param(self):
        return self._config.zero_config.offload_param

    def zero_use_cpu_optimizer(self):
        if self._config.zero_config.offload_optimizer is not None:
            return self._config.zero_config.offload_optimizer.device in [OffloadDeviceEnum.cpu, OffloadDeviceEnum.nvme]
        return False

    def zero_cpu_offload(self):
        if self._config.zero_config.offload_optimizer is not None:
            return self._config.zero_config.offload_optimizer.device == OffloadDeviceEnum.cpu
        return False

    def zero_partial_offload(self):
        return getattr(self._config.zero_config.offload_optimizer, "ratio", 1.0)

    def super_offload(self):
        return getattr(self._config.zero_config.offload_optimizer, "super_offload", False)

    def cpuadam_cores_perc(self):
        return getattr(self._config.zero_config.offload_optimizer, "cpuadam_cores_perc", 0.9)

    def zero_sub_group_size(self):
        return self._config.zero_config.sub_group_size

    def zero_optimization_stage(self):
        return self._config.zero_optimization_stage

    def mics_shard_size(self):
        return self._config.mics_shard_size

    def zero_reduce_bucket_size(self):
        return self._config.zero_config.reduce_bucket_size

    def zero_multi_rank_bucket_allreduce(self):
        return self._config.zero_config.use_multi_rank_bucket_allreduce

    def zero_allgather_bucket_size(self):
        return self._config.zero_config.allgather_bucket_size

    def zero_optimization_partition_gradients(self):
        return self.zero_optimization_stage() >= ZeroStageEnum.gradients

    def zero_optimization_partition_weights(self):
        return self.zero_optimization_stage() >= ZeroStageEnum.weights

    def is_first_weights_partition_group(self):
        ret = True if self.mics_shard_size() < 0 \
            and self.zero_optimization_partition_weights() else False
        if self.mics_shard_size() > 0 and self.global_rank < self.mics_shard_size():
            ret = True
        return ret

    def zero_contiguous_gradients(self):
        return self._config.zero_config.contiguous_gradients

    def zero_load_from_fp32_weights(self):
        return self._config.zero_config.load_from_fp32_weights

    def zero_elastic_checkpoint(self):
        return self._config.zero_config.elastic_checkpoint

    def zero_nvme_offload_optimizer(self):
        return getattr(self.optimizer, "swap_optimizer", False)

    def zero_max_live_parameters(self):
        return self._config.zero_config.max_live_parameters

    def zero_max_reuse_distance(self):
        return self._config.zero_config.max_reuse_distance

    def zero_prefetch_bucket_size(self):
        return self._config.zero_config.prefetch_bucket_size

    def zero_module_granularity_threshold(self):
        return self._config.zero_config.module_granularity_threshold

    def zero_param_persistence_threshold(self):
        return self._config.zero_config.param_persistence_threshold

    def zero_model_persistence_threshold(self):
        return self._config.zero_config.model_persistence_threshold

    def zero_gather_16bit_weights_on_model_save(self):
        return self._config.zero_config.gather_16bit_weights_on_model_save

    def zero_grad_hooks(self):
        return self._config.zero_config.grad_hooks

    def zero_legacy_stage1(self):
        return self._config.zero_config.legacy_stage1

    def zero_ignore_unused_parameters(self):
        return self._config.zero_config.ignore_unused_parameters

    def zero_allgather_partitions(self):
        return self._config.zero_config.allgather_partitions

    def zero_round_robin_gradients(self):
        return self._config.zero_config.round_robin_gradients

    def zero_hpz_partition_size(self):
        return self._config.zero_config.zero_hpz_partition_size

    def zero_quantized_weights(self):
        return self._config.zero_config.zero_quantized_weights

    def zero_quantized_nontrainable_weights(self):
        return self._config.zero_config.zero_quantized_nontrainable_weights

    def zero_quantized_gradients(self):
        return self._config.zero_config.zero_quantized_gradients

    def zeropp_loco_param(self):
        return self._config.zero_config.zeropp_loco_param

    def zero_log_trace_cache_warnings(self):
        return self._config.zero_config.log_trace_cache_warnings

    def is_sanity_checks_enabled(self):
        return self._config.zero_config.enable_sanity_checks

    # =====================================================
    # Tensor Parallelism Configuration Accessors
    # =====================================================

    def tensor_parallel_config(self):
        return self._config.tensor_parallel_config

    def autotp_size(self):
        return self._config.tensor_parallel_config.autotp_size

    # =====================================================
    # FP16/BF16/AMP Configuration Accessors
    # =====================================================

    def graph_harvesting(self):
        return self._config.graph_harvesting

    def fp16_enabled(self):
        return self._config.float16_config.enabled

    def bfloat16_enabled(self):
        return self._config.bfloat16_config.enabled

    def fp16_master_weights_and_gradients(self):
        return self._config.float16_config.fp16_master_weights_and_grads

    def amp_enabled(self):
        return self._config.amp_enabled

    def amp_params(self):
        return self._config.amp_params

    def torch_autocast_enabled(self) -> bool:
        return self._config.torch_autocast_enabled

    def torch_autocast_dtype(self) -> torch.dtype:
        return self._config.torch_autocast_dtype

    def torch_autocast_lower_precision_safe_modules(self) -> List[str]:
        from deepspeed.runtime.torch_autocast import get_default_autocast_lower_precision_modules
        module_names = self._config.torch_autocast_lower_precision_safe_modules
        return get_default_autocast_lower_precision_modules() if module_names is None else module_names

    def fp16_auto_cast(self):
        return self._config.float16_config.auto_cast

    def loss_scale(self):
        return self._config.float16_config.loss_scale

    def dynamic_loss_scale(self):
        return self._config.float16_config.loss_scale == 0

    def initial_dynamic_scale(self):
        return self._config.float16_config.initial_dynamic_scale()

    def dynamic_loss_scale_args(self):
        return self._config.float16_config.dynamic_loss_scale_args()

    # =====================================================
    # Communication Configuration Accessors
    # =====================================================

    @property
    def communication_data_type(self):
        res = self._config.communication_data_type
        if res is not None:
            return res

        if self.fp16_enabled():
            return torch.float16

        if self.bfloat16_enabled():
            return torch.bfloat16

        return torch.float32

    @communication_data_type.setter
    def communication_data_type(self, value):
        self._config.communication_data_type = value

    def postscale_gradients(self):
        return not self._config.prescale_gradients

    def gradient_predivide_factor(self):
        return self._config.gradient_predivide_factor

    # =====================================================
    # Miscellaneous Configuration Accessors
    # =====================================================

    def steps_per_print(self):
        return self._config.steps_per_print

    def dump_state(self):
        return self._config.dump_state

    def gradient_clipping(self):
        return self._config.gradient_clipping

    def swap_tensor_config(self):
        return self._config.swap_tensor_config

    def aio_config(self):
        return self._config.aio_config

    def zenflow_config(self):
        return self._config.zero_config.zenflow

    def use_node_local_storage(self):
        return self._config.use_node_local_storage

    def load_universal_checkpoint(self):
        return self._config.load_universal_checkpoint

    def dataloader_drop_last(self):
        return self._config.dataloader_drop_last

    # =====================================================
    # Data Type Helpers
    # =====================================================

    def get_data_types(self):
        model_dtype = torch.float32
        if self.fp16_enabled():
            model_dtype = torch.float16
        elif self.bfloat16_enabled():
            model_dtype = torch.bfloat16

        if self._config.grad_accum_dtype is None:
            grad_accum_dtype = model_dtype
        else:
            grad_accum_dtype = DtypeEnum(self._config.grad_accum_dtype).value
        return (model_dtype, grad_accum_dtype)

    # =====================================================
    # DeepCompile Configuration Accessors
    # =====================================================

    def is_deepcompile_enabled(self) -> bool:
        return self._config.compile_config.deepcompile

    def is_deepcompile_active(self) -> bool:
        return self._deepcompile_active

    @property
    def is_compiled(self) -> bool:
        return self._is_compiled

    # =====================================================
    # Parallel Group Accessors
    # =====================================================

    def get_data_parallel_rank(self):
        from deepspeed.utils import groups
        return groups.get_data_parallel_rank()

    def get_tensor_parallel_rank(self):
        from deepspeed.utils import groups
        return groups.get_tensor_model_parallel_rank()

    def get_model_parallel_rank(self):
        from deepspeed.utils import groups
        return groups.get_model_parallel_rank()

    def get_sequence_parallel_group(self):
        return self.seq_parallel_group

    # =====================================================
    # Training Info Accessors
    # =====================================================

    def get_batch_info(self):
        """Get all training batch related settings.

        Returns:
            train_batch_size (int): The effective training batch size.
            train_micro_batch_size_per_gpu (int): Batch size per GPU per step.
            gradient_accumulation_steps (int): Number of gradient accumulation steps.
        """
        return (
            self.train_batch_size,
            self.train_micro_batch_size_per_gpu,
            self.gradient_accumulation_steps,
        )

    def get_global_grad_norm(self) -> float:
        """Return the 2-norm of all gradients.

        Returns:
            float: norm
        """
        return self._global_grad_norm

    def get_lr(self):
        """Get current learning rates from the optimizer."""
        if self.optimizer is None:
            return [0]
        return self.optimizer.param_groups[0]['lr'] if hasattr(
            self.optimizer, 'param_groups') else [self.optimizer.get_lr()]

    def get_type(self):
        """Get optimizer type name."""
        return self.optimizer_name()

    def get_mom(self):
        """Get momentum values from optimizer."""
        if self.optimizer is None:
            return [0]
        return [
            group['betas'] if 'betas' in group else [0, 0]
            for group in self.optimizer.param_groups
        ]

    def get_pld_theta(self):
        """Get progressive layer drop theta value."""
        if self.progressive_layer_drop:
            return self.progressive_layer_drop.get_theta()
        else:
            return None

    # =====================================================
    # Optimizer Event Helpers
    # =====================================================

    def _optimizer_has_ckpt_event_prologue(self):
        return self.optimizer is not None and hasattr(self.optimizer, 'checkpoint_event_prologue')

    def _optimizer_has_ckpt_event_epilogue(self):
        return self.optimizer is not None and hasattr(self.optimizer, 'checkpoint_event_epilogue')
