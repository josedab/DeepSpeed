# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

"""
Optimizer wrapper module for DeepSpeed engine modularization.

This module handles optimizer creation, configuration, and management including
support for FP16, BF16, and ZeRO optimization strategies.
"""

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from typing import Callable, Dict, Union, Iterable, List, Any, Optional

from deepspeed.runtime.zero.stage_1_and_2 import DeepSpeedZeroOptimizer
from deepspeed.runtime.zenflow.zenflow_stage_1_and_2 import ZenFlowZeroOptimizer
from deepspeed.runtime.zero.parameter_offload import DeepSpeedZeRoOffload
from deepspeed.runtime.zero.utils import is_zero_supported_optimizer, ZeRORuntimeException
from deepspeed.runtime.zero.config import ZeroStageEnum

from deepspeed.runtime.fp16.fused_optimizer import FP16_Optimizer
from deepspeed.runtime.fp16.unfused_optimizer import FP16_UnfusedOptimizer
from deepspeed.runtime.bf16_optimizer import BF16_Optimizer

from deepspeed.runtime.config import (
    DEEPSPEED_OPTIMIZERS,
    ADAGRAD_OPTIMIZER,
    ADAM_OPTIMIZER,
    ADAMW_OPTIMIZER,
    LAMB_OPTIMIZER,
    ONEBIT_ADAM_OPTIMIZER,
    ONEBIT_LAMB_OPTIMIZER,
    ZERO_ONE_ADAM_OPTIMIZER,
    MUADAM_OPTIMIZER,
    MUADAMW_OPTIMIZER,
    MUSGD_OPTIMIZER,
    LION_OPTIMIZER,
    MUON_OPTIMIZER,
    TORCH_ADAM_PARAM,
    ADAM_W_MODE,
    ADAM_W_MODE_DEFAULT,
)

from deepspeed.runtime.constants import (
    BFLOAT16,
    FP16,
    AMP,
    DDP_BFLOAT16,
)
from deepspeed.runtime.zero.config import ZERO_OPTIMIZATION

from deepspeed.ops.adam import FusedAdam
from deepspeed.runtime.utils import DummyOptim
from deepspeed.runtime import lr_schedules
from deepspeed.runtime.progressive_layer_drop import ProgressiveLayerDrop
from deepspeed.runtime.eigenvalue import Eigenvalue
from deepspeed.runtime.zero.muon.muon_optimizer import MuonWithAuxAdam

from deepspeed.utils import logger, log_dist, groups
from deepspeed import comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.utils.timer import NoopTimer

from ..pipe.module import PipelineModule
from ...moe.utils import is_moe_param, configure_moe_param_groups

try:
    import apex
    from apex import amp
    APEX_INSTALLED = True
except ImportError:
    APEX_INSTALLED = False


class OptimizerManager:
    """
    Manages optimizer creation, configuration, and wrapping for DeepSpeed engine.

    This class handles the complex logic of:
    - Creating basic optimizers (Adam, AdamW, LAMB, Lion, etc.)
    - Wrapping optimizers for FP16/BF16 training
    - Configuring ZeRO optimization stages
    - Creating and configuring learning rate schedulers
    - Setting up progressive layer drop and eigenvalue computation
    """

    def __init__(self, engine):
        """
        Initialize the OptimizerManager.

        Args:
            engine: The DeepSpeed engine instance that this manager belongs to.
        """
        self.engine = engine
        self.basic_optimizer = None
        self.optimizer = None
        self.lr_scheduler = None

    def configure_optimizer(self, client_optimizer, model_parameters):
        """
        Main optimizer configuration entry point.

        Configures the optimizer based on client-provided optimizer or DeepSpeed config.
        Wraps the basic optimizer with appropriate wrappers (FP16, BF16, ZeRO).

        Args:
            client_optimizer: User-provided optimizer or callable, or None.
            model_parameters: Model parameters to optimize.

        Returns:
            tuple: (optimizer, basic_optimizer) - The wrapped optimizer and the base optimizer.
        """
        if client_optimizer is None:
            if self.engine.has_moe_layers:
                model_parameters = configure_moe_param_groups(model_parameters)
            basic_optimizer = self.create_basic_optimizer(model_parameters)
            log_dist(f"Using DeepSpeed Optimizer param name {self.engine.optimizer_name()} as basic optimizer", ranks=[0])
        else:
            if isinstance(client_optimizer, tuple(self._supported_optims())):
                basic_optimizer = client_optimizer
                log_dist('Using client Optimizer as basic optimizer', ranks=[0])
            else:
                basic_optimizer = client_optimizer(model_parameters)
                log_dist('Using client callable to create basic optimizer', ranks=[0])

            if self._should_warn_cpu_optimizer(basic_optimizer):
                if self.engine.zero_force_ds_cpu_optimizer():
                    msg = (
                        f'You are using ZeRO-Offload with a client provided optimizer '
                        f'({type(basic_optimizer)}) which in most cases will yield poor performance. '
                        f'Please either use deepspeed.ops.adam.DeepSpeedCPUAdam or set an optimizer '
                        f'in your ds-config (https://www.deepspeed.ai/docs/config-json/#optimizer-parameters). '
                        f'If you really want to use a custom optimizer w. ZeRO-Offload and understand '
                        f'the performance impacts you can also set <"zero_force_ds_cpu_optimizer": false> '
                        f'in your configuration file.'
                    )
                    raise ZeRORuntimeException(msg)

        # Remove empty param groups
        basic_optimizer.param_groups[:] = [pg for pg in basic_optimizer.param_groups if len(pg["params"]) != 0]
        log_dist("Removing param_group that has no 'params' in the basic Optimizer", ranks=[0])

        self._check_for_duplicates(basic_optimizer)

        self.basic_optimizer = basic_optimizer
        log_dist(f"DeepSpeed Basic Optimizer = {basic_optimizer.__class__.__name__}", ranks=[0])

        optimizer_wrapper = self._do_optimizer_sanity_check(basic_optimizer)

        if optimizer_wrapper == ZERO_OPTIMIZATION:
            self.optimizer = self.configure_zero_optimizer(basic_optimizer)
        elif optimizer_wrapper == AMP:
            self.optimizer = self._configure_amp_optimizer(basic_optimizer)
        elif optimizer_wrapper in [FP16, DDP_BFLOAT16]:
            lp_dtype = torch.float16 if optimizer_wrapper == FP16 else torch.bfloat16
            self.optimizer = self.configure_fp16_optimizer(basic_optimizer, lp_dtype)
        elif optimizer_wrapper == BFLOAT16:
            self.optimizer = self.configure_bf16_optimizer(basic_optimizer)
        else:
            self.optimizer = basic_optimizer

        log_dist(f"DeepSpeed Final Optimizer = {self.optimizer.__class__.__name__}", ranks=[0])

        return self.optimizer, self.basic_optimizer

    def create_basic_optimizer(self, model_parameters):
        """
        Create the base optimizer based on DeepSpeed configuration.

        Args:
            model_parameters: Model parameters to optimize.

        Returns:
            Optimizer: The created base optimizer.
        """
        optimizer_parameters = self.engine.optimizer_params()
        if optimizer_parameters is None:
            optimizer_parameters = {}

        if "max_grad_norm" in optimizer_parameters.keys():
            raise ValueError(
                "'max_grad_norm' is not supported as an optimizer parameter, please switch to using "
                "the deepspeed parameter 'gradient_clipping' see: "
                "https://www.deepspeed.ai/docs/config-json/#gradient-clipping for more details"
            )

        optimizer_name = self.engine.optimizer_name()

        if optimizer_name in [ADAM_OPTIMIZER, ADAMW_OPTIMIZER]:
            return self._create_adam_optimizer(model_parameters, optimizer_parameters)
        elif optimizer_name == ADAGRAD_OPTIMIZER:
            return self._create_adagrad_optimizer(model_parameters, optimizer_parameters)
        elif optimizer_name == LAMB_OPTIMIZER:
            return self.create_lamb(model_parameters, optimizer_parameters)
        elif optimizer_name == ONEBIT_ADAM_OPTIMIZER:
            return self._create_onebit_adam(model_parameters, optimizer_parameters)
        elif optimizer_name == ZERO_ONE_ADAM_OPTIMIZER:
            return self._create_zero_one_adam(model_parameters, optimizer_parameters)
        elif optimizer_name == ONEBIT_LAMB_OPTIMIZER:
            return self._create_onebit_lamb(model_parameters, optimizer_parameters)
        elif optimizer_name == LION_OPTIMIZER:
            return self._create_lion_optimizer(model_parameters, optimizer_parameters)
        elif optimizer_name == MUADAM_OPTIMIZER:
            return self._create_muadam(model_parameters, optimizer_parameters)
        elif optimizer_name == MUADAMW_OPTIMIZER:
            return self._create_muadamw(model_parameters, optimizer_parameters)
        elif optimizer_name == MUSGD_OPTIMIZER:
            return self._create_musgd(model_parameters, optimizer_parameters)
        elif optimizer_name == MUON_OPTIMIZER:
            return self._create_muon_optimizer(model_parameters, optimizer_parameters)
        else:
            return self._create_torch_optimizer(model_parameters, optimizer_parameters)

    def create_adam(self, model_parameters, optimizer_parameters=None):
        """
        Create an Adam/AdamW optimizer.

        Args:
            model_parameters: Model parameters to optimize.
            optimizer_parameters: Optimizer-specific parameters.

        Returns:
            Optimizer: Adam or AdamW optimizer.
        """
        if optimizer_parameters is None:
            optimizer_parameters = self.engine.optimizer_params() or {}
        return self._create_adam_optimizer(model_parameters, optimizer_parameters)

    def create_adamw(self, model_parameters, optimizer_parameters=None):
        """
        Create an AdamW optimizer.

        Args:
            model_parameters: Model parameters to optimize.
            optimizer_parameters: Optimizer-specific parameters.

        Returns:
            Optimizer: AdamW optimizer.
        """
        if optimizer_parameters is None:
            optimizer_parameters = self.engine.optimizer_params() or {}
        optimizer_parameters = optimizer_parameters.copy()
        optimizer_parameters[ADAM_W_MODE] = True
        return self._create_adam_optimizer(model_parameters, optimizer_parameters)

    def create_lamb(self, model_parameters, optimizer_parameters=None):
        """
        Create a FusedLamb optimizer.

        Args:
            model_parameters: Model parameters to optimize.
            optimizer_parameters: Optimizer-specific parameters.

        Returns:
            Optimizer: FusedLamb optimizer.
        """
        if optimizer_parameters is None:
            optimizer_parameters = self.engine.optimizer_params() or {}

        from deepspeed.ops.lamb import FusedLamb
        return FusedLamb(model_parameters, **optimizer_parameters)

    def create_lion(self, model_parameters, optimizer_parameters=None):
        """
        Create a Lion optimizer.

        Args:
            model_parameters: Model parameters to optimize.
            optimizer_parameters: Optimizer-specific parameters.

        Returns:
            Optimizer: FusedLion or DeepSpeedCPULion optimizer.
        """
        if optimizer_parameters is None:
            optimizer_parameters = self.engine.optimizer_params() or {}
        return self._create_lion_optimizer(model_parameters, optimizer_parameters)

    def create_adagrad(self, model_parameters, optimizer_parameters=None):
        """
        Create an Adagrad optimizer.

        Args:
            model_parameters: Model parameters to optimize.
            optimizer_parameters: Optimizer-specific parameters.

        Returns:
            Optimizer: Adagrad optimizer.
        """
        if optimizer_parameters is None:
            optimizer_parameters = self.engine.optimizer_params() or {}
        return self._create_adagrad_optimizer(model_parameters, optimizer_parameters)

    def create_lr_scheduler(self):
        """
        Create and configure the learning rate scheduler.

        Uses client-provided scheduler or creates one from DeepSpeed config.

        Returns:
            _LRScheduler or None: The configured learning rate scheduler.
        """
        if self.engine.client_lr_scheduler:
            if isinstance(self.engine.client_lr_scheduler, Callable):
                log_dist('DeepSpeed using client callable to create LR scheduler', ranks=[0])
                self.lr_scheduler = self.engine.client_lr_scheduler(self.basic_optimizer)
            else:
                log_dist('DeepSpeed using client LR scheduler', ranks=[0])
                self.lr_scheduler = self.engine.client_lr_scheduler
        else:
            # Load lr scheduler from json configuration
            lr_scheduler = self._scheduler_from_config(self.optimizer)
            log_dist(f"DeepSpeed using configured LR scheduler = {self.engine.scheduler_name()}", ranks=[0])
            self.lr_scheduler = lr_scheduler

        log_dist(f'DeepSpeed LR Scheduler = {self.lr_scheduler}', ranks=[0])
        return self.lr_scheduler

    def configure_zero_optimizer(self, basic_optimizer):
        """
        Configure ZeRO optimization.

        Wraps the basic optimizer with the appropriate ZeRO optimizer
        based on the configured stage (1, 2, or 3).

        Args:
            basic_optimizer: The base optimizer to wrap.

        Returns:
            Optimizer: ZeRO-wrapped optimizer.
        """
        zero_stage = self.engine.zero_optimization_stage()
        mics_shard_size = self.engine.mics_shard_size()
        model_dtype, gradient_accumulation_dtype = self.engine.get_data_types()

        if self.engine.bfloat16_enabled():
            check_grad_overflow = self.engine._config.bfloat16_config.check_grad_overflow
        elif self.engine.fp16_enabled():
            check_grad_overflow = True
        else:
            check_grad_overflow = False

        timers = self.engine.timers if self.engine.wall_clock_breakdown() else NoopTimer()

        if basic_optimizer is None:
            basic_optimizer = DummyOptim(list(self.engine.module.parameters()))

        if self.engine.zero_legacy_stage1():
            raise Exception(
                "The deprecated version of ZeRO Stage 1 is not supported in deepspeed >= 0.5.9. "
                "Please downgrade to a version less than 0.5.9 if you need to use this deprecated version of ZeRO."
            )

        if zero_stage <= ZeroStageEnum.gradients:
            return self._configure_zero_stage_1_2(
                basic_optimizer, timers, model_dtype, gradient_accumulation_dtype,
                check_grad_overflow, zero_stage
            )
        elif zero_stage == ZeroStageEnum.weights:
            return self._configure_zero_stage_3(
                basic_optimizer, timers, model_dtype, gradient_accumulation_dtype,
                check_grad_overflow, mics_shard_size
            )
        else:
            raise NotImplementedError(f"ZeRO stage {zero_stage} not implemented")

    def configure_fp16_optimizer(self, basic_optimizer, low_precision_dtype=torch.float16):
        """
        Configure FP16 optimization.

        Wraps the basic optimizer with FP16_Optimizer or FP16_UnfusedOptimizer.

        Args:
            basic_optimizer: The base optimizer to wrap.
            low_precision_dtype: The low precision dtype to use (default: torch.float16).

        Returns:
            Optimizer: FP16-wrapped optimizer.
        """
        initial_dynamic_scale = self.engine.initial_dynamic_scale()
        dynamic_loss_args = self.engine.dynamic_loss_scale_args()
        clip_grad = self.engine.gradient_clipping()

        if APEX_INSTALLED:
            fused_opts = (apex.optimizers.FusedAdam, FusedAdam)
        else:
            fused_opts = FusedAdam

        if isinstance(basic_optimizer, fused_opts) \
                or self.engine.optimizer_name() in [ONEBIT_ADAM_OPTIMIZER, ZERO_ONE_ADAM_OPTIMIZER]:
            if self.engine.dynamic_loss_scale():
                log_dist('Creating fp16 optimizer with dynamic loss scale', ranks=[0])
                timers = self.engine.timers if self.engine.wall_clock_breakdown() else NoopTimer()
                optimizer = FP16_Optimizer(
                    basic_optimizer,
                    deepspeed=self.engine,
                    low_precision_dtype=low_precision_dtype,
                    dynamic_loss_scale=True,
                    initial_dynamic_scale=initial_dynamic_scale,
                    dynamic_loss_args=dynamic_loss_args,
                    mpu=self.engine.mpu,
                    clip_grad=clip_grad,
                    fused_adam_legacy=self.engine.optimizer_legacy_fusion(),
                    timers=timers,
                    has_moe_layers=self.engine.has_moe_layers,
                )
            else:
                log_dist(f'Creating fp16 optimizer with static loss scale: {self.engine.loss_scale()}', ranks=[0])
                timers = self.engine.timers if self.engine.wall_clock_breakdown() else NoopTimer()
                optimizer = FP16_Optimizer(
                    basic_optimizer,
                    deepspeed=self.engine,
                    low_precision_dtype=low_precision_dtype,
                    static_loss_scale=self.engine.loss_scale(),
                    mpu=self.engine.mpu,
                    clip_grad=clip_grad,
                    fused_adam_legacy=self.engine.optimizer_legacy_fusion(),
                    timers=timers,
                    has_moe_layers=self.engine.has_moe_layers,
                )
        else:
            log_dist('Creating fp16 unfused optimizer with dynamic loss scale', ranks=[0])
            optimizer = FP16_UnfusedOptimizer(
                basic_optimizer,
                deepspeed=self.engine,
                static_loss_scale=self.engine.loss_scale(),
                dynamic_loss_scale=self.engine.dynamic_loss_scale(),
                dynamic_loss_args=dynamic_loss_args,
                mpu=self.engine.mpu,
                clip_grad=clip_grad,
                fused_lamb_legacy=self.engine.optimizer_name() == LAMB_OPTIMIZER,
            )

        return optimizer

    def configure_bf16_optimizer(self, basic_optimizer):
        """
        Configure BF16 optimization.

        Wraps the basic optimizer with BF16_Optimizer.

        Args:
            basic_optimizer: The base optimizer to wrap.

        Returns:
            Optimizer: BF16-wrapped optimizer.
        """
        clip_grad = self.engine.gradient_clipping()

        if basic_optimizer is None:
            basic_optimizer = DummyOptim(list(self.engine.module.parameters()))

        log_dist('Creating BF16 optimizer', ranks=[0])

        timers = self.engine.timers if self.engine.wall_clock_breakdown() else NoopTimer()
        optimizer = BF16_Optimizer(
            basic_optimizer,
            self.engine.param_names,
            bfloat16_config=self.engine._config.bfloat16_config,
            mpu=self.engine.mpu,
            clip_grad=clip_grad,
            allgather_bucket_size=self.engine.zero_allgather_bucket_size(),
            dp_process_group=self.engine.seq_data_parallel_group,
            timers=timers,
            grad_acc_dtype=self.engine.get_data_types()[1],
            graph_harvesting=self.engine.graph_harvesting(),
            has_moe_layers=self.engine.has_moe_layers
        )

        return optimizer

    def get_model_parameters(self):
        """
        Get model parameters for optimization.

        Retrieves all trainable parameters from the model, handling
        MoE layers if present.

        Returns:
            Iterable: Model parameters for the optimizer.
        """
        params = list(self.engine.module.parameters())
        if self.engine.has_moe_layers:
            params = configure_moe_param_groups(params)
        return params

    def configure_progressive_layer_drop(self):
        """
        Configure progressive layer drop (PLD).

        Returns:
            ProgressiveLayerDrop: Configured PLD instance.
        """
        pld = ProgressiveLayerDrop(
            theta=self.engine.pld_theta(),
            gamma=self.engine.pld_gamma()
        )
        return pld

    def configure_eigenvalue(self):
        """
        Configure eigenvalue computation.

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

    # ========== Private Helper Methods ==========

    def _create_adam_optimizer(self, model_parameters, optimizer_parameters):
        """Create Adam/AdamW optimizer with appropriate backend."""
        optimizer_params = optimizer_parameters.copy()
        torch_adam = optimizer_params.pop(TORCH_ADAM_PARAM, False)
        adam_w_mode = optimizer_params.pop(ADAM_W_MODE, ADAM_W_MODE_DEFAULT)

        # Optimizer name of Adam forces AdamW logic unless adam_w_mode is explicitly set
        effective_adam_w_mode = self.engine.optimizer_name() == ADAMW_OPTIMIZER or adam_w_mode

        if torch_adam:
            if not effective_adam_w_mode:
                optimizer = torch.optim.Adam(model_parameters, **optimizer_params)
            else:
                optimizer = torch.optim.AdamW(model_parameters, **optimizer_params)
        else:
            if self.engine.zero_use_cpu_optimizer():
                from deepspeed.ops.adam import DeepSpeedCPUAdam, ZenFlowCPUAdam
                CPUAdam = ZenFlowCPUAdam if self.engine.zenflow else DeepSpeedCPUAdam

                zenflow_kwargs = {'overlap_step': self.engine.overlap_step} if self.engine.zenflow else {}
                optimizer = CPUAdam(
                    model_parameters,
                    **optimizer_params,
                    adamw_mode=effective_adam_w_mode,
                    **zenflow_kwargs
                )
            else:
                optimizer = FusedAdam(
                    model_parameters,
                    **optimizer_params,
                    adam_w_mode=effective_adam_w_mode,
                )

        return optimizer

    def _create_adagrad_optimizer(self, model_parameters, optimizer_parameters):
        """Create Adagrad optimizer."""
        if self.engine.zero_use_cpu_optimizer():
            from deepspeed.ops.adagrad import DeepSpeedCPUAdagrad
            return DeepSpeedCPUAdagrad(model_parameters, **optimizer_parameters)
        else:
            return torch.optim.Adagrad(model_parameters, **optimizer_parameters)

    def _create_lion_optimizer(self, model_parameters, optimizer_parameters):
        """Create Lion optimizer."""
        if self.engine.zero_use_cpu_optimizer():
            from deepspeed.ops.lion import DeepSpeedCPULion
            return DeepSpeedCPULion(model_parameters, **optimizer_parameters)
        else:
            from deepspeed.ops.lion import FusedLion
            return FusedLion(model_parameters, **optimizer_parameters)

    def _create_onebit_adam(self, model_parameters, optimizer_parameters):
        """Create 1-bit Adam optimizer."""
        assert not self.engine.zero_optimization(), "1bit-Adam is not compatible with ZeRO"
        from deepspeed.runtime.fp16.onebit.adam import OnebitAdam

        optimizer = OnebitAdam(model_parameters, self.engine, **optimizer_parameters)
        if not self.engine.fp16_enabled():
            logger.warning("Currently the convergence of 1-bit Adam is only verified under FP16")
        return optimizer

    def _create_zero_one_adam(self, model_parameters, optimizer_parameters):
        """Create 0/1 Adam optimizer."""
        assert not self.engine.zero_optimization(), "0/1 Adam is not compatible with ZeRO"
        from deepspeed.runtime.fp16.onebit.zoadam import ZeroOneAdam

        optimizer = ZeroOneAdam(model_parameters, self.engine, **optimizer_parameters)
        if not self.engine.fp16_enabled():
            logger.warning('Currently the convergence of 0/1 Adam is only verified under FP16')
        return optimizer

    def _create_onebit_lamb(self, model_parameters, optimizer_parameters):
        """Create 1-bit LAMB optimizer."""
        assert not self.engine.zero_optimization(), "1bit-Lamb is not compatible with ZeRO"
        from deepspeed.runtime.fp16.onebit.lamb import OnebitLamb

        optimizer = OnebitLamb(model_parameters, self.engine, **optimizer_parameters)
        if not self.engine.fp16_enabled():
            logger.warning("Currently the convergence of 1-bit Lamb is only verified under FP16")
        return optimizer

    def _create_muadam(self, model_parameters, optimizer_parameters):
        """Create MuAdam optimizer."""
        try:
            from mup import MuAdam
        except ImportError:
            logger.error("Install mup to use MuAdam optimizer")
            raise
        return MuAdam(model_parameters, **optimizer_parameters)

    def _create_muadamw(self, model_parameters, optimizer_parameters):
        """Create MuAdamW optimizer."""
        try:
            from mup import MuAdamW
        except ImportError:
            logger.error("Install mup to use MuAdamW optimizer")
            raise
        return MuAdamW(model_parameters, **optimizer_parameters)

    def _create_musgd(self, model_parameters, optimizer_parameters):
        """Create MuSGD optimizer."""
        try:
            from mup import MuSGD
        except ImportError:
            logger.error("Install mup to use MuSGD optimizer")
            raise
        return MuSGD(model_parameters, **optimizer_parameters)

    def _create_muon_optimizer(self, model_parameters, optimizer_parameters):
        """Create Muon optimizer with auxiliary Adam."""
        zero_stage = self.engine.zero_optimization_stage()
        assert zero_stage <= ZeroStageEnum.gradients, "Muon optimizer is not yet compatible with ZeRO Stage 3"

        if not all([hasattr(p, 'use_muon') for p in model_parameters]):
            msg = (
                "Muon optimizer is used, but the use_muon attribute is NOT configured for some of the model parameters, "
                "please set by `param.use_muon = True / False` for all params"
            )
            logger.error(msg)

        muon_params = [p for p in model_parameters if p.use_muon]
        non_muon_params = [p for p in model_parameters if not p.use_muon]
        param_groups = []

        if muon_params:
            accepted_parameters = {}
            for key in ["lr", "momentum", "weight_decay", "muon_lr"]:
                if key in optimizer_parameters:
                    if key == "muon_lr":  # muon_lr will override lr
                        accepted_parameters['lr'] = optimizer_parameters[key]
                    else:
                        accepted_parameters[key] = optimizer_parameters[key]
            param_groups.append(dict(params=muon_params, use_muon=True, **accepted_parameters))

        if non_muon_params:
            accepted_parameters = {}
            for key in ["lr", "betas", "eps", "weight_decay", "adam_lr"]:
                if key in optimizer_parameters:
                    if key == "adam_lr":  # adam_lr will override lr
                        accepted_parameters['lr'] = optimizer_parameters[key]
                    else:
                        accepted_parameters[key] = optimizer_parameters[key]
            param_groups.append(dict(params=non_muon_params, use_muon=False, **accepted_parameters))

        return MuonWithAuxAdam(param_groups)

    def _create_torch_optimizer(self, model_parameters, optimizer_parameters):
        """Create a standard PyTorch optimizer."""
        torch_optimizer = getattr(torch.optim, self.engine.optimizer_name())
        return torch_optimizer(model_parameters, **optimizer_parameters)

    def _configure_zero_stage_1_2(self, basic_optimizer, timers, model_dtype,
                                   gradient_accumulation_dtype, check_grad_overflow, zero_stage):
        """Configure ZeRO Stage 1 or 2 optimizer."""
        overlap_comm = self.engine.zero_overlap_comm()
        contiguous_gradients = self.engine.zero_contiguous_gradients()
        round_robin_gradients = self.engine.zero_round_robin_gradients()

        assert not isinstance(basic_optimizer, DummyOptim), f"zero stage {zero_stage} requires an optimizer"

        log_dist(f'Creating {model_dtype} ZeRO stage {zero_stage} optimizer', ranks=[0])

        if isinstance(self.engine.module, PipelineModule):
            if overlap_comm:
                logger.warning("Pipeline parallelism does not support overlapped communication, will be disabled.")
                overlap_comm = False

        Stage1And2ZeroOptimizer = DeepSpeedZeroOptimizer if not self.engine.zenflow else ZenFlowZeroOptimizer.create(
            zenflow_config=self.engine.zenflow_config()
        )

        optimizer = Stage1And2ZeroOptimizer(
            basic_optimizer,
            self.engine.param_names,
            timers=timers,
            optimizer_params=self.engine.optimizer_params(),
            static_loss_scale=self.engine.loss_scale(),
            dynamic_loss_scale=self.engine.dynamic_loss_scale(),
            dynamic_loss_args=self.engine.dynamic_loss_scale_args(),
            clip_grad=self.engine.gradient_clipping(),
            contiguous_gradients=contiguous_gradients,
            reduce_bucket_size=self.engine.zero_reduce_bucket_size(),
            use_multi_rank_bucket_allreduce=self.engine.zero_multi_rank_bucket_allreduce(),
            allgather_bucket_size=self.engine.zero_allgather_bucket_size(),
            dp_process_group=self.engine.seq_data_parallel_group,
            expert_parallel_group=self.engine.expert_parallel_group if self.engine.has_moe_layers else None,
            expert_data_parallel_group=self.engine.expert_data_parallel_group if self.engine.has_moe_layers else None,
            reduce_scatter=self.engine.zero_reduce_scatter(),
            overlap_comm=overlap_comm,
            offload_optimizer_config=self.engine.zero_offload_optimizer(),
            zenflow_config=self.engine.zenflow_config(),
            mpu=self.engine.mpu,
            postscale_gradients=self.engine.postscale_gradients(),
            gradient_predivide_factor=self.engine.gradient_predivide_factor(),
            gradient_accumulation_steps=self.engine.gradient_accumulation_steps(),
            ignore_unused_parameters=self.engine.zero_ignore_unused_parameters(),
            partition_grads=zero_stage == ZeroStageEnum.gradients,
            round_robin_gradients=round_robin_gradients,
            has_moe_layers=self.engine.has_moe_layers,
            fp16_master_weights_and_gradients=self.engine.fp16_master_weights_and_gradients(),
            gradient_accumulation_dtype=gradient_accumulation_dtype,
            communication_data_type=self.engine.communication_data_type,
            elastic_checkpoint=self.engine.zero_elastic_checkpoint(),
            check_grad_overflow=check_grad_overflow
        )

        return optimizer

    def _configure_zero_stage_3(self, basic_optimizer, timers, model_dtype,
                                 gradient_accumulation_dtype, check_grad_overflow, mics_shard_size):
        """Configure ZeRO Stage 3 optimizer."""
        assert not self.engine.has_moe_layers, "MoE not supported with Stage 3"

        if isinstance(basic_optimizer, DummyOptim):
            log_dist("Creating ZeRO Offload", ranks=[0])
            zero_param_parallel_group = groups._get_zero_param_intra_parallel_group()
            if self.engine.zero_hpz_partition_size() > 1 and zero_param_parallel_group is None:
                self.engine._set_zero_group_parallelism()
                zero_param_parallel_group = groups._get_zero_param_intra_parallel_group()

            optimizer = DeepSpeedZeRoOffload(
                self.engine.module,
                timers=timers,
                ds_config=self.engine.config,
                overlap_comm=self.engine.zero_overlap_comm(),
                prefetch_bucket_size=self.engine.zero_prefetch_bucket_size(),
                max_reuse_distance=self.engine.zero_max_reuse_distance(),
                max_live_parameters=self.engine.zero_max_live_parameters(),
                param_persistence_threshold=self.engine.zero_param_persistence_threshold(),
                model_persistence_threshold=self.engine.zero_model_persistence_threshold(),
                offload_param_config=self.engine.zero_offload_param(),
                mpu=self.engine.mpu,
                zero_param_parallel_group=zero_param_parallel_group,
                zero_quantized_weights=self.engine.zero_quantized_weights(),
                zero_quantized_nontrainable_weights=self.engine.zero_quantized_nontrainable_weights(),
                zero_module_granularity_threshold=self.engine.zero_module_granularity_threshold(),
                log_trace_cache_warnings=self.engine.zero_log_trace_cache_warnings(),
            )
        else:
            log_dist(
                f'Creating fp16 ZeRO stage 3 optimizer,'
                f' MiCS is enabled {mics_shard_size > 0},'
                f' Hierarchical params gather {self.engine._config.mics_hierarchial_params_gather}',
                ranks=[0]
            )

            if mics_shard_size > 0:
                return self._return_mics_optimizer(basic_optimizer, timers, gradient_accumulation_dtype)

            log_dist(f'Creating {model_dtype} ZeRO stage 3 optimizer', ranks=[0])
            from deepspeed.runtime.zero.stage3 import DeepSpeedZeroOptimizer_Stage3
            from deepspeed.runtime.superoffload.superoffload_stage3 import SuperOffloadOptimizer_Stage3

            Stage3ZeroOptimizer = (
                DeepSpeedZeroOptimizer_Stage3 if not self.engine.super_offload()
                else SuperOffloadOptimizer_Stage3
            )

            optimizer = Stage3ZeroOptimizer(
                self.engine.module,
                basic_optimizer,
                self.engine.param_names,
                timers=timers,
                ds_config=self.engine.config,
                static_loss_scale=self.engine.loss_scale(),
                dynamic_loss_scale=self.engine.dynamic_loss_scale(),
                dynamic_loss_args=self.engine.dynamic_loss_scale_args(),
                clip_grad=self.engine.gradient_clipping(),
                contiguous_gradients=self.engine.zero_contiguous_gradients(),
                reduce_bucket_size=self.engine.zero_reduce_bucket_size(),
                prefetch_bucket_size=self.engine.zero_prefetch_bucket_size(),
                max_reuse_distance=self.engine.zero_max_reuse_distance(),
                max_live_parameters=self.engine.zero_max_live_parameters(),
                param_persistence_threshold=self.engine.zero_param_persistence_threshold(),
                model_persistence_threshold=self.engine.zero_model_persistence_threshold(),
                dp_process_group=self.engine.seq_data_parallel_group,
                all2all_process_group=self.engine.local_all_to_all_group,
                reduce_scatter=self.engine.zero_reduce_scatter(),
                overlap_comm=self.engine.zero_overlap_comm(),
                offload_optimizer_config=self.engine.zero_offload_optimizer(),
                offload_param_config=self.engine.zero_offload_param(),
                zenflow_config=self.engine.zenflow_config(),
                sub_group_size=self.engine.zero_sub_group_size(),
                offload_ratio=self.engine.zero_partial_offload(),
                mpu=self.engine.mpu,
                postscale_gradients=self.engine.postscale_gradients(),
                gradient_predivide_factor=self.engine.gradient_predivide_factor(),
                gradient_accumulation_steps=self.engine.gradient_accumulation_steps(),
                aio_config=self.engine.aio_config(),
                gradient_accumulation_dtype=gradient_accumulation_dtype,
                communication_data_type=self.engine.communication_data_type,
                zero_hpz_partition_size=self.engine.zero_hpz_partition_size(),
                zero_quantized_weights=self.engine.zero_quantized_weights(),
                zero_quantized_nontrainable_weights=self.engine.zero_quantized_nontrainable_weights(),
                zero_module_granularity_threshold=self.engine.zero_module_granularity_threshold(),
                zeropp_loco_param=self.engine.zeropp_loco_param(),
                log_trace_cache_warnings=self.engine.zero_log_trace_cache_warnings(),
                enable_sanity_checks=self.engine.is_sanity_checks_enabled(),
                cpuadam_cores_perc=self.engine.cpuadam_cores_perc(),
            )

        return optimizer

    def _return_mics_optimizer(self, basic_optimizer, timers, gradient_accumulation_dtype):
        """Create MiCS optimizer."""
        from deepspeed.runtime.zero.mics import MiCS_Optimizer

        optimizer = MiCS_Optimizer(
            self.engine.module,
            basic_optimizer,
            self.engine.param_names,
            timers=timers,
            ds_config=self.engine.config,
            static_loss_scale=self.engine.loss_scale(),
            dynamic_loss_scale=self.engine.dynamic_loss_scale(),
            dynamic_loss_args=self.engine.dynamic_loss_scale_args(),
            clip_grad=self.engine.gradient_clipping(),
            contiguous_gradients=self.engine.zero_contiguous_gradients(),
            reduce_bucket_size=self.engine.zero_reduce_bucket_size(),
            prefetch_bucket_size=self.engine.zero_prefetch_bucket_size(),
            max_reuse_distance=self.engine.zero_max_reuse_distance(),
            max_live_parameters=self.engine.zero_max_live_parameters(),
            param_persistence_threshold=self.engine.zero_param_persistence_threshold(),
            model_persistence_threshold=self.engine.zero_model_persistence_threshold(),
            dp_process_group=self.engine.seq_data_parallel_group,
            reduce_scatter=self.engine.zero_reduce_scatter(),
            overlap_comm=self.engine.zero_overlap_comm(),
            offload_optimizer_config=self.engine.zero_offload_optimizer(),
            offload_param_config=self.engine.zero_offload_param(),
            sub_group_size=self.engine.zero_sub_group_size(),
            mpu=self.engine.mpu,
            postscale_gradients=self.engine.postscale_gradients(),
            gradient_predivide_factor=self.engine.gradient_predivide_factor(),
            gradient_accumulation_steps=self.engine.gradient_accumulation_steps(),
            aio_config=self.engine.aio_config(),
            gradient_accumulation_dtype=gradient_accumulation_dtype,
            communication_data_type=self.engine.communication_data_type
        )
        return optimizer

    def _configure_amp_optimizer(self, basic_optimizer):
        """Configure AMP (Automatic Mixed Precision) optimizer."""
        amp_params = self.engine.amp_params()
        log_dist(f"Initializing AMP with these params: {amp_params}", ranks=[0])
        model, optimizer = amp.initialize(self.engine.module, basic_optimizer, **amp_params)
        self.engine._set_client_model(model)
        self.engine._broadcast_model()
        return optimizer

    def _scheduler_from_config(self, optimizer):
        """Create learning rate scheduler from DeepSpeed configuration."""
        scheduler_name = self.engine.scheduler_name()
        if scheduler_name is not None:
            if hasattr(lr_schedules, scheduler_name):
                scheduler = getattr(lr_schedules, scheduler_name)
            else:
                assert hasattr(torch.optim.lr_scheduler, scheduler_name), \
                    f"DeepSpeed does not recognize LR scheduler {scheduler_name}"
                scheduler = getattr(torch.optim.lr_scheduler, scheduler_name)

            scheduler_params = self.engine.scheduler_params()
            instantiated_scheduler = scheduler(optimizer, **scheduler_params)
            return instantiated_scheduler
        else:
            return None

    def _do_optimizer_sanity_check(self, basic_optimizer):
        """
        Perform sanity checks on optimizer configuration.

        Returns the type of optimizer wrapper needed.
        """
        model_dtype, grad_accum_dtype = self.engine.get_data_types()
        zero_enabled = self.engine.zero_optimization()
        amp_enabled = self.engine.amp_enabled()

        # Config based assertions
        assert not (amp_enabled and zero_enabled), \
            "Amp and ZeRO are not currently compatible, please use (legacy) fp16 mode which performs similar to amp opt_mode=O2"

        if zero_enabled:
            if not is_zero_supported_optimizer(basic_optimizer):
                assert self.engine.zero_allow_untested_optimizer(), \
                    'You are using an untested ZeRO Optimizer. Please add <"zero_allow_untested_optimizer": true> in the configuration file to use it.'

                if self.engine.global_rank == 0:
                    logger.warning("**** You are using ZeRO with an untested optimizer, proceed with caution *****")

            if (model_dtype == torch.bfloat16 and grad_accum_dtype == torch.float32
                and self.engine.zero_optimization_stage() == 1 and not self.engine.zero_cpu_offload()):
                return BFLOAT16
            return ZERO_OPTIMIZATION

        elif amp_enabled:
            if model_dtype != grad_accum_dtype:
                raise NotImplementedError(
                    "Model data type and gradient accumulation data type must be equal to use Amp"
                )
            if model_dtype == torch.bfloat16 or model_dtype == torch.float16:
                raise NotImplementedError("Cannot enable both amp with (legacy) fp16 or bfloat16 mode")
            try:
                logger.info("Initializing Apex amp from: {}".format(amp.__path__))
            except NameError:
                raise RuntimeError("Unable to import apex/amp, please make sure it is installed")
            return AMP

        # Data type checks
        elif model_dtype == grad_accum_dtype:
            if model_dtype == torch.float32:
                return None
            if model_dtype == torch.bfloat16 and self.engine.pipeline_parallelism:
                logger.warning(
                    "**** BF16 gradient accumulation is not safe numerically with large number of "
                    "accumulation steps, proceed with caution *****"
                )
                return BFLOAT16
            return FP16 if model_dtype == torch.float16 else DDP_BFLOAT16

        elif model_dtype == torch.bfloat16 and grad_accum_dtype == torch.float32:
            return BFLOAT16

        else:
            raise NotImplementedError(f"unsupported mix of {model_dtype=} and {grad_accum_dtype=}")

        return None

    def _check_for_duplicates(self, optimizer):
        """Check if parameters are duplicated in optimizer param_groups."""
        for name, param in self.engine.module.named_parameters():
            param_id = id(param)

            def ids_list(group):
                return [id(param) for param in group]

            occurrence = sum([
                ids_list(group['params']).count(param_id) if param_id in ids_list(group['params']) else 0
                for group in optimizer.param_groups
            ])
            assert occurrence <= 1, \
                f"Parameter with name: {name} occurs multiple times in optimizer.param_groups. " \
                f"Make sure it only appears once to prevent undefined behavior."

    def _supported_optims(self):
        """Get list of supported optimizer types."""
        FairseqOptimizer = None
        try:
            from fairseq.optim.fairseq_optimizer import FairseqOptimizer
        except ImportError:
            pass

        expected_optim_types = [Optimizer]
        if FairseqOptimizer:
            expected_optim_types.append(FairseqOptimizer)
        return expected_optim_types

    def _should_warn_cpu_optimizer(self, basic_optimizer):
        """Check if we should warn about CPU optimizer performance."""
        import deepspeed
        return (
            self.engine.zero_use_cpu_optimizer()
            and not isinstance(basic_optimizer, deepspeed.ops.adam.DeepSpeedCPUAdam)
            and not isinstance(basic_optimizer, deepspeed.ops.lion.DeepSpeedCPULion)
        )

    def is_supported_optimizer(self, optimizer_name):
        """
        Check if an optimizer name is supported by DeepSpeed.

        Args:
            optimizer_name: Name of the optimizer.

        Returns:
            bool: True if supported, False otherwise.
        """
        return (
            optimizer_name in DEEPSPEED_OPTIMIZERS
            or getattr(torch.optim, optimizer_name, None) is not None
        )
