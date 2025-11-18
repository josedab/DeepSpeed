# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

"""
Training Coordinator module for DeepSpeed engine modularization.

This module handles the training loop operations including forward, backward,
and optimizer step coordination. It manages gradient accumulation, loss scaling,
and training state tracking.
"""

import torch
from contextlib import contextmanager
from deepspeed.utils import logger, log_dist, instrument_w_nvtx
from deepspeed.runtime.utils import see_memory_usage, DummyOptim
from deepspeed.compile.util import deepcompile_backward_prologue
from deepspeed.runtime.torch_autocast import autocast_if_enabled
from deepspeed.accelerator import get_accelerator
from deepspeed.runtime.zero.config import ZeroStageEnum

# Try to import apex for AMP support
try:
    from apex import amp
    APEX_INSTALLED = True
except ImportError:
    APEX_INSTALLED = False


class TrainingCoordinator:
    """
    Coordinates training operations for the DeepSpeed engine.

    This class manages:
    - Forward pass execution with prologue/epilogue
    - Backward pass with gradient scaling
    - Optimizer step execution
    - Training state tracking (micro_steps, global_steps, losses)
    - Gradient accumulation boundary management
    """

    def __init__(self, engine):
        """
        Initialize the TrainingCoordinator with a reference to the engine.

        Args:
            engine: The DeepSpeed engine instance that owns this coordinator
        """
        self.engine = engine

        # Training state
        self._micro_steps = 0
        self._global_steps = 0
        self._global_samples = 0
        self._losses = None
        self._is_gradient_accumulation_boundary = None
        self._step_applied = False
        self._global_grad_norm = 0.0
        self._skipped_steps = 0
        self._gas_boundary_ctr = 0
        self._warn_unscaled_loss = True
        self._inside_no_sync_ctxt = False
        self._block_eigenvalue = {}

    @property
    def micro_steps(self):
        """Get the current micro step count."""
        return self._micro_steps

    @micro_steps.setter
    def micro_steps(self, value):
        """Set the current micro step count."""
        self._micro_steps = value

    @property
    def global_steps(self):
        """Get the current global step count."""
        return self._global_steps

    @global_steps.setter
    def global_steps(self, value):
        """Set the current global step count."""
        self._global_steps = value

    @property
    def global_samples(self):
        """Get the total samples processed."""
        return self._global_samples

    @global_samples.setter
    def global_samples(self, value):
        """Set the total samples processed."""
        self._global_samples = value

    @property
    def losses(self):
        """Get the accumulated losses."""
        return self._losses

    @losses.setter
    def losses(self, value):
        """Set the accumulated losses."""
        self._losses = value

    @property
    def step_applied(self):
        """Check if the last step was applied (no overflow)."""
        return self._step_applied

    @property
    def global_grad_norm(self):
        """Get the global gradient norm from the last step."""
        return self._global_grad_norm

    @property
    def skipped_steps(self):
        """Get the number of skipped steps due to overflow."""
        return self._skipped_steps

    @skipped_steps.setter
    def skipped_steps(self, value):
        """Set the number of skipped steps."""
        self._skipped_steps = value

    @property
    def gas_boundary_ctr(self):
        """Get the gradient accumulation step boundary counter."""
        return self._gas_boundary_ctr

    @gas_boundary_ctr.setter
    def gas_boundary_ctr(self, value):
        """Set the gradient accumulation step boundary counter."""
        self._gas_boundary_ctr = value

    @property
    def warn_unscaled_loss(self):
        """Get whether to warn about unscaled loss."""
        return self._warn_unscaled_loss

    @warn_unscaled_loss.setter
    def warn_unscaled_loss(self, value):
        """Set whether to warn about unscaled loss."""
        self._warn_unscaled_loss = value

    @property
    def inside_no_sync_ctxt(self):
        """Check if currently inside a no_sync context."""
        return self._inside_no_sync_ctxt

    def train(self, mode=True):
        """
        Set the engine to training mode.

        Args:
            mode: True for training mode, False for evaluation mode
        """
        self._warn_unscaled_loss = True
        self.engine.module.train(mode)

    def eval(self):
        """
        Set the engine to evaluation mode.
        """
        self._warn_unscaled_loss = True
        self.engine.module.train(False)

    @instrument_w_nvtx
    def forward(self, *inputs, **kwargs):
        """
        Execute forward propagation.

        Args:
            *inputs: Variable length input list
            **kwargs: Variable length keyword arguments

        Returns:
            The loss or output from the model forward pass
        """
        from deepspeed.utils.logging import print_json_dist
        from deepspeed.runtime.utils import get_ma_status

        if self.engine.autotuning_profile_model_info():
            ma = get_ma_status()

        if self.engine.is_deepcompile_enabled() and not self.engine.is_deepcompile_active() and not self.engine.is_compiled:
            from deepspeed.utils import log_dist_once
            log_dist_once(
                "DeepCompile is enabled but engine.compile() has not been called; executing without DeepCompile until compile() runs.",
                ranks=[0])

        if self.engine.is_deepcompile_active() and hasattr(self.engine, "launch_compile_passes"):
            # We can't have this in forward prologue as the compiler compiles hooks including the forward prologue.
            self.engine.launch_compile_passes(self._global_steps)

        with autocast_if_enabled(self.engine):
            loss = self.engine.module(*inputs, **kwargs)

        if self.engine.autotuning_profile_model_info():
            activation_mem = get_ma_status() - ma
            self.engine.autotuning_model_info["activation_mem_per_gpu"] = activation_mem
            print_json_dist(self.engine.autotuning_model_info, [0], path=self.engine.autotuning_model_info_path())
            exit()

        return loss

    def _forward_prologue(self, inputs, kwargs):
        """
        Pre-forward operations including memory usage, profiling, and input casting.

        Args:
            inputs: Forward pass inputs
            kwargs: Forward pass keyword arguments

        Returns:
            Modified (inputs, kwargs) if changes were made, None otherwise
        """
        return_modified = False

        if not self.engine.autotuning_profile_model_info():
            see_memory_usage("Engine before forward", force=self.engine.memory_breakdown())

        flops_profiler_active = (self.engine.flops_profiler_enabled()
                                 and self._global_steps == self.engine.flops_profiler_profile_step()
                                 and self.engine.global_rank == 0)

        # used to check quantization happens at step 0!
        if self._global_steps == 0 and hasattr(self.engine, "compression_scheduler"):
            self.engine.compression_scheduler.step(step_zero_check=True)
            if self.engine.quantizer:
                tensor_to_quantize = self.engine.optimizer.bit16_groups if self.engine.zero_optimization_stage(
                ) == 2 else self.engine.optimizer.fp16_groups
                if self.engine.compression_scheduler.weight_quantization_enabled:
                    self.engine.quantizer.quantize(
                        tensor_to_quantize,
                        (self.engine.optimizer.overflow if self.engine.fp16_enabled() else False),
                        self.engine.eigenvalue_enabled(),
                        None,
                    )
                    return_modified = True

        if flops_profiler_active:
            self.engine.flops_profiler.start_profile(ignore_list=None)

        if kwargs is not None:
            if self.engine.module.training:
                if self.engine.progressive_layer_drop:
                    kwargs.update(self.engine.progressive_layer_drop.get_state())

            if self.engine.__class__.__name__ != "PipelineEngine":
                # TODO: The above if condition is a HACK since for PipelineEngine
                # it's difficult to inject argument in forward pass.
                if self.engine.module.training and self.engine.curriculum_enabled_legacy():
                    self.engine.curriculum_scheduler_legacy.update_difficulty(self._global_steps + 1)
                    if self.engine.curriculum_params_legacy()["curriculum_type"] == "seqlen":
                        kwargs.update({"curriculum_seqlen": self.engine.curriculum_scheduler_legacy.get_current_difficulty()})
                        return_modified = True

        if self.engine.module.training and self.engine.random_ltd_enabled():
            self.engine.random_ltd_scheduler.update_seq(self._global_steps)

        if self.engine.training_dataloader is None:
            self.engine.tput_timer.start()

        self._start_timers(self.engine.engine_timers.forward_timers)

        if self.engine.zero_optimization_partition_weights():
            # Enable automated discovery of external parameters by indicating that
            # we are in a forward pass.
            for module in self.engine.module.modules():
                module._parameters._in_forward = True

        if self.engine.fp16_auto_cast():
            inputs = self._cast_inputs_half(inputs)
            return_modified = True

        if return_modified:
            return inputs, kwargs

    def _forward_epilogue(self):
        """
        Post-forward operations including disabling parameter discovery and stopping timers.
        """
        if self.engine.zero_optimization_partition_weights():
            # Disable automated discovery of external parameters
            for module in self.engine.module.modules():
                module._parameters._in_forward = False

        self._stop_timers(self.engine.engine_timers.forward_timers)

        flops_profiler_active = (self.engine.flops_profiler_enabled()
                                 and self._global_steps == self.engine.flops_profiler_profile_step()
                                 and self.engine.global_rank == 0)

        if flops_profiler_active:
            self.engine.flops_profiler.stop_profile()

        if not self.engine.autotuning_profile_model_info():
            see_memory_usage("Engine after forward", force=self.engine.memory_breakdown())

    def _cast_inputs_half(self, inputs):
        """
        Recursively cast inputs to half precision.

        Args:
            inputs: Inputs to cast (can be tensor, list, tuple, or dict)

        Returns:
            Inputs cast to half precision
        """
        if isinstance(inputs, (list, tuple)):
            new_inputs = []
            for v in inputs:
                new_inputs.append(self._cast_inputs_half(v))
            return inputs.__class__(new_inputs)
        elif isinstance(inputs, dict):
            new_inputs = {}
            for k, v in inputs.items():
                new_inputs[k] = self._cast_inputs_half(v)
            return new_inputs
        elif hasattr(inputs, 'half') and inputs.is_floating_point():
            return inputs.half()
        else:
            return inputs

    def _backward_prologue(self, loss, scale_wrt_gas=True):
        """
        Pre-backward operations including loss scaling and logging.

        Args:
            loss: The loss tensor
            scale_wrt_gas: Whether to scale loss with respect to gradient accumulation steps

        Returns:
            Scaled loss tensor
        """
        see_memory_usage("Engine before backward", force=self.engine.memory_breakdown())
        if self.engine.scale_wrt_gas is not None:
            scale_wrt_gas = self.engine.scale_wrt_gas

        # scale loss w.r.t. gradient accumulation if reduction is not disabled
        do_gradient_reduction = self.engine.enable_backward_allreduce and not self._inside_no_sync_ctxt and not self.engine.is_deepcompile_active()
        if do_gradient_reduction and self.engine.gradient_accumulation_steps() > 1 and scale_wrt_gas:
            loss = self._scale_loss_by_gas(loss.float())

        # Log training loss
        mean_loss = loss.mean().detach()
        self._losses = mean_loss if self._losses is None else self._losses + mean_loss
        if self.engine.monitor.enabled:
            if self.is_gradient_accumulation_boundary():
                if self.engine.global_rank == 0:
                    self.engine.summary_events = [(
                        "Train/Samples/train_loss",
                        self._losses.item(),
                        self._global_samples,
                    )]
                    self.engine.monitor.write_events(self.engine.summary_events)

        if self.engine.is_deepcompile_active():
            deepcompile_backward_prologue(self.is_gradient_accumulation_boundary())

        if self.engine.zenflow and self.engine.auto_update:
            self.engine.optimizer.zenflow_state ^= 1

        return loss

    def _backward_epilogue(self):
        """
        Post-backward operations including gradient allreduce.
        """
        self._start_timers(self.engine.engine_timers.backward_reduce_timers)
        if self.engine.enable_backward_allreduce and not self._inside_no_sync_ctxt:
            # Traditional code path that allreduces the module parameter grads
            self.engine.allreduce_gradients()

        self._stop_timers(self.engine.engine_timers.backward_reduce_timers)
        see_memory_usage("Engine after backward", force=self.engine.memory_breakdown())

    def _do_optimizer_backward(self, loss, retain_graph):
        """
        Execute backward pass through the optimizer.

        Args:
            loss: The loss tensor
            retain_graph: Whether to retain the computation graph
        """
        self._start_timers(self.engine.engine_timers.backward_inner_timers)
        if self.engine.zero_optimization():
            self.engine.optimizer.is_gradient_accumulation_boundary = self.is_gradient_accumulation_boundary()
            self.engine.optimizer.backward(loss, retain_graph=retain_graph)
        elif self.engine.amp_enabled():
            # AMP requires delaying unscale when inside gradient accumulation boundaries
            # https://nvidia.github.io/apex/advanced.html#gradient-accumulation-across-iterations
            delay_unscale = not self.is_gradient_accumulation_boundary()
            with amp.scale_loss(loss, self.engine.optimizer, delay_unscale=delay_unscale) as scaled_loss:
                scaled_loss.backward(retain_graph=retain_graph)
        elif self.engine.fp16_enabled():
            if self.engine.eigenvalue_enabled():
                self.engine.optimizer.backward(loss, create_graph=True, retain_graph=True)
            else:
                self.engine.optimizer.backward(loss, retain_graph=retain_graph)
        elif self.engine.bfloat16_enabled():
            self.engine.optimizer.backward(loss, retain_graph=retain_graph)
        else:
            if self.engine.torch_autocast_z0_gradscaler:
                if self.engine.eigenvalue_enabled():
                    self.engine.torch_autocast_z0_gradscaler.scale(loss).backward(create_graph=True, retain_graph=True)
                else:
                    self.engine.torch_autocast_z0_gradscaler.scale(loss).backward(retain_graph=retain_graph)
            elif self.engine.eigenvalue_enabled():
                loss.backward(create_graph=True, retain_graph=True)
            else:
                loss.backward(retain_graph=retain_graph)
        self._stop_timers(self.engine.engine_timers.backward_inner_timers)

    @instrument_w_nvtx
    def backward(self, loss, retain_graph=False, scale_wrt_gas=True):
        """
        Execute backward pass on the loss.

        Args:
            loss: Torch tensor on which to execute backward propagation
            retain_graph: Whether to retain the computation graph for multiple backward passes
            scale_wrt_gas: Whether to scale loss with respect to gradient accumulation steps

        Returns:
            The (possibly scaled) loss tensor
        """
        assert self.engine.optimizer is not None and not isinstance(self.engine.optimizer, DummyOptim), \
            "must provide optimizer during init in order to use backward"

        self._start_timers(self.engine.engine_timers.backward_timers)
        loss = self._backward_prologue(loss, scale_wrt_gas)
        self._do_optimizer_backward(loss, retain_graph)
        self._backward_epilogue()
        self._stop_timers(self.engine.engine_timers.backward_timers)

        return loss

    def _scale_loss_by_gas(self, prescaled_loss, eval_micro_batches=None):
        """
        Scale loss for gradient accumulation.

        In pipeline evaluation, there is an option to use different micro-bs, which creates
        different number of micro batches, thus the training gas is not valid in this case.
        Need to use the number of eval_micro_batches.

        Args:
            prescaled_loss: The loss before scaling
            eval_micro_batches: Optional number of evaluation micro batches

        Returns:
            Scaled loss
        """
        scaling_factor = self.engine.gradient_accumulation_steps() if eval_micro_batches is None else eval_micro_batches
        if isinstance(prescaled_loss, torch.Tensor):
            scaled_loss = prescaled_loss / scaling_factor
        elif isinstance(prescaled_loss, tuple) or isinstance(prescaled_loss, list):
            scaled_loss = []
            for l in prescaled_loss:
                if isinstance(l, torch.Tensor):
                    scaled_loss.append(l / scaling_factor)
                else:
                    scaled_loss.append(l)
        else:
            scaled_loss = prescaled_loss
            if self._warn_unscaled_loss:
                logger.warning(f"DeepSpeed unable to scale loss because of type: {type(prescaled_loss)}")
                self._warn_unscaled_loss = False

        return scaled_loss

    def _take_model_step(self, lr_kwargs, block_eigenvalue={}):
        """
        Execute the optimizer step.

        Args:
            lr_kwargs: Keyword arguments for the learning rate scheduler
            block_eigenvalue: Block eigenvalue dictionary for quantization
        """
        from deepspeed.runtime.utils import clip_grad_norm_

        if self.engine.gradient_clipping() > 0.0:
            if self.engine.torch_autocast_z0_gradscaler:
                # Unscale for gradient clipping
                self.engine.torch_autocast_z0_gradscaler.unscale_(self.engine.optimizer)
            if not (self.engine.fp16_enabled() or self.engine.bfloat16_enabled() or self.engine.amp_enabled() or self.engine.zero_optimization()):
                self._clip_fp32_gradients()
            elif self.engine.amp_enabled():
                # AMP's recommended way of doing clipping
                # https://nvidia.github.io/apex/advanced.html#gradient-clipping
                master_params = amp.master_params(self.engine.optimizer)
                clip_grad_norm_(parameters=master_params, max_norm=self.engine.gradient_clipping(), mpu=self.engine.mpu)
        if self.engine.torch_autocast_z0_gradscaler:
            self.engine.torch_autocast_z0_gradscaler.step(self.engine.optimizer)
            self.engine.torch_autocast_z0_gradscaler.update()
        else:
            self.engine.optimizer.step()

        if hasattr(self.engine.optimizer, '_global_grad_norm'):
            self._global_grad_norm = self.engine.optimizer._global_grad_norm

        # Quantize the updated parameter if there is no overflow
        if self.engine.quantizer:
            tensor_to_quantize = self.engine.optimizer.bit16_groups if self.engine.zero_optimization_stage(
            ) == 2 else self.engine.optimizer.fp16_groups
            if self.engine.compression_scheduler.weight_quantization_enabled:
                self.engine.quantizer.quantize(
                    tensor_to_quantize,
                    (self.engine.optimizer.overflow if self.engine.fp16_enabled() else False),
                    self.engine.eigenvalue_enabled(),
                    block_eigenvalue,
                )
        # zero grad in basic optimizer could be unreliable and may not exhibit
        # the behavior that we want
        if self.engine.bfloat16_enabled():
            # TODO: Temporary until bf16_optimizer and zero_optimizer are integrated
            if self.engine.zero_optimization() and hasattr(self.engine.optimizer, "zero_grad"):
                self.engine.optimizer.zero_grad()
            else:
                pass
        elif self.engine.zero_optimization() or self.engine.fp16_enabled() or self.engine.amp_enabled():
            self.engine.optimizer.zero_grad()
        else:
            self.zero_grad()

        # Check overflow here since in DS fp16 optimizer, the overflow is updated in above step() function.
        overflow = False
        if hasattr(self.engine.optimizer, "overflow"):
            overflow = self.engine.optimizer.overflow
        self._step_applied = not overflow

        if overflow:
            self._skipped_steps += 1
        else:
            self.engine.compression_scheduler.step()
            if self.engine.lr_scheduler is not None:
                try:
                    self.engine.lr_scheduler.step(**(lr_kwargs or {}))
                except TypeError:
                    # XXX Hack to work with Megatron 2.0 and DeepSpeed pipelines.
                    # We don't currently have a way to specify lr_kwargs from
                    # pipe_engine.train_batch()
                    self.engine.lr_scheduler.step(self.engine.train_batch_size())

        if self.engine.steps_per_print() is not None:
            report_progress = self.engine.global_rank == 0 if self.engine.global_rank else True
            if report_progress and (self._global_steps + 1) % self.engine.steps_per_print() == 0:
                self.engine._report_progress(self._global_steps + 1)

        self._losses = None
        self._global_steps += 1
        self._global_samples += self.engine.train_batch_size()

    def _clip_fp32_gradients(self):
        """
        Clip FP32 gradients to the configured max norm.
        """
        from deepspeed.runtime.utils import clip_grad_norm_
        clip_grad_norm_(parameters=self.engine.module.parameters(), max_norm=self.engine.gradient_clipping(), mpu=self.engine.mpu)

    def step(self, lr_kwargs=None):
        """
        Execute the weight update step after forward and backward propagation.

        Args:
            lr_kwargs: Keyword arguments for the learning rate scheduler
        """
        from deepspeed.utils.logging import print_json_dist
        from deepspeed.utils.timer import (FORWARD_GLOBAL_TIMER, BACKWARD_GLOBAL_TIMER, STEP_GLOBAL_TIMER)

        assert not self._inside_no_sync_ctxt, \
            "It is illegal to call Engine.step() inside no_sync context manager"

        see_memory_usage("Engine before step", force=self.engine.memory_breakdown())

        # Check early because self.global_steps is incremented at some point here.
        # TODO: Delay self.global_steps increment until very end of this function.
        flops_profiler_active = self.engine.flops_profiler_enabled(
        ) and self._global_steps == self.engine.flops_profiler_profile_step() and self.engine.global_rank == 0

        self._start_timers(self.engine.engine_timers.step_timers)

        assert self.engine.optimizer is not None and not isinstance(self.engine.optimizer, DummyOptim), \
            "must provide optimizer during init in order to use step"

        report_progress = False

        self._step_applied = False  # assume False, will flip to True

        if self.engine.zenflow:
            self.engine.optimizer._sync_selective_optimizer_lr()
            if self.engine.auto_update:
                self.engine.update_interval += 1

        # Update the model when we reach gradient accumulation boundaries
        if self.is_gradient_accumulation_boundary():
            self._gas_boundary_ctr += 1

            if self.engine.checkpoint_engine.is_decoupled():
                self.engine._commit_decoupled_checkpoint()

            if (self.engine.eigenvalue_enabled() and (self._gas_boundary_ctr % self.engine.eigenvalue_gas_boundary_resolution() == 0)
                    and self.engine.quantizer.any_precision_switch()):
                log_dist("computing eigenvalue...", ranks=[0])
                self._block_eigenvalue = self.engine.eigenvalue.compute_eigenvalue(self.engine.module, self.engine.device,
                                                                           self.engine.optimizer.cur_scale)

            if self.engine.progressive_layer_drop:
                self.engine.progressive_layer_drop.update_state(self._global_steps)

            if (self.engine.eigenvalue_enabled() and not self._gas_boundary_ctr % self.engine.eigenvalue_gas_boundary_resolution()
                    and self.engine.quantizer.any_precision_switch()):
                self._take_model_step(lr_kwargs, self._block_eigenvalue)
            else:
                self._take_model_step(lr_kwargs)

            report_progress = self.engine.global_rank == 0 if self.engine.global_rank else True

        if self.engine.zenflow:
            self.engine._zenflow_step(lr_kwargs)

        self.engine.tput_timer.stop(global_step=self.is_gradient_accumulation_boundary(), report_speed=report_progress)

        self._stop_timers(self.engine.engine_timers.step_timers)

        # Log learning rate
        if self.engine.monitor.enabled:
            if self.is_gradient_accumulation_boundary():
                if self.engine.global_rank == 0:
                    self.engine.summary_events = [("Train/Samples/lr", self.engine.get_lr()[0], self._global_samples)]

                    if self.engine.fp16_enabled() and hasattr(self.engine.optimizer, "cur_scale"):
                        self.engine.summary_events.append((
                            "Train/Samples/loss_scale",
                            self.engine.optimizer.cur_scale,
                            self._global_samples,
                        ))

                    if (self.engine.eigenvalue_enabled()
                            and not self._gas_boundary_ctr % self.engine.eigenvalue_gas_boundary_resolution()):
                        ev_values = self._block_eigenvalue.values()
                        for i in range(len(ev_values)):
                            self.engine.summary_events.append((
                                f"Train/Eigenvalues/ModelBlockParam_{i}",
                                self.engine.ev_values[i][0],
                                self._global_samples,
                            ))
                    self.engine.monitor.write_events(self.engine.summary_events)

        # Check flops profiling
        if flops_profiler_active:
            if self.engine.autotuning_enabled():
                self.engine.flops = self.engine.flops_profiler.get_total_flops() * 3
                self.engine.fwd_duration = self.engine.flops_profiler.get_total_duration()
            else:
                self.engine.flops_profiler.print_model_profile(
                    profile_step=self._global_steps,
                    module_depth=self.engine.flops_profiler_module_depth(),
                    top_modules=self.engine.flops_profiler_top_modules(),
                    detailed=self.engine.flops_profiler_detailed(),
                    output_file=self.engine.flops_profiler_output_file(),
                )
            self.engine.flops_profiler.end_profile()

        if self.engine.autotuning_enabled() and self._global_steps == (self.engine.autotuning_end_profile_step() + 1):
            self._autotuning_exit()

        if self.engine.wall_clock_breakdown():
            # Log micro timing and reset
            self.engine.timers.log(names=self.engine.engine_timers.micro_timers, memory_breakdown=self.engine.memory_breakdown())

        if self.engine.wall_clock_breakdown() or self.engine.flops_profiler_enabled():
            # Log global timing and reset
            if self.is_gradient_accumulation_boundary():
                if self.engine.monitor.enabled:
                    self.engine._write_monitor()

                if self.engine.has_moe_layers:
                    fwd_time = self.engine.timers(FORWARD_GLOBAL_TIMER).elapsed(reset=False)
                    self._print_forward_breakdown(fwd_time=fwd_time)

                self.engine.timers.log(self.engine.engine_timers.global_timers)

        self._micro_steps += 1
        see_memory_usage("Engine after step", force=self.engine.memory_breakdown())

    def _autotuning_exit(self):
        """
        Handle exit for autotuning profile completion.
        """
        import os
        from deepspeed.utils.logging import print_json_dist
        from deepspeed.utils.timer import FORWARD_GLOBAL_TIMER, BACKWARD_GLOBAL_TIMER, STEP_GLOBAL_TIMER

        if self.engine.global_rank == 0:
            msg = self.engine.timers.get_mean([
                FORWARD_GLOBAL_TIMER,
                BACKWARD_GLOBAL_TIMER,
                STEP_GLOBAL_TIMER,
            ], reset=False)
            titer = 0.0
            titer += msg[FORWARD_GLOBAL_TIMER] if FORWARD_GLOBAL_TIMER in msg else 0
            titer += msg[BACKWARD_GLOBAL_TIMER] if BACKWARD_GLOBAL_TIMER in msg else 0
            titer += msg[STEP_GLOBAL_TIMER] if STEP_GLOBAL_TIMER in msg else 0
            titer *= self.engine.gradient_accumulation_steps()
            msg["latency"] = titer
            msg["FLOPS_per_gpu"] = self.engine.flops * 1_000_000 * self.engine.gradient_accumulation_steps() / titer
            msg["throughput"] = self.engine.train_batch_size() * 1_000_000 / \
                msg["latency"]
            print_json_dist(msg, [0], path=self.engine.autotuning_metric_path())
            log_dist(
                f"Wrote metrics to {self.engine.autotuning_metric_path()}, {os.path.abspath(self.engine.autotuning_metric_path())}",
                ranks=[0])
            import atexit
            atexit.register(print, "Autotuning: done with running current ds config.")
        exit()

    def _print_forward_breakdown(self, fwd_time):
        """
        Print forward pass timing breakdown for MoE layers.

        Args:
            fwd_time: Forward pass time in milliseconds
        """
        gate_time = 0.0
        moe_time = 0.0
        falltoall = 0.0
        salltoall = 0.0

        for gate in self.engine.gate_modules:
            gate_time += gate.gate_time

        for l in self.engine.moe_layers:
            moe_time += l.time_moe
            falltoall += l.time_falltoall
            salltoall += l.time_salltoall

        # TODO: Allreduce/average them across ranks for more accurate timing.
        log_dist(
            f"time (ms) | fwd: {fwd_time:.2f} (fwd_moe: {moe_time:.2f}, 1st_a2a: {falltoall:.2f}, 2nd_a2a: {salltoall:.2f}, top_k: {gate_time:.2f})",
            ranks=[0])

    def is_gradient_accumulation_boundary(self):
        """
        Query whether the current micro-batch is at the boundary of
        gradient accumulation, and thus will trigger gradient reductions and
        an optimizer step.

        Returns:
            bool: if the current step is a gradient accumulation boundary.
        """
        if self._is_gradient_accumulation_boundary is None:
            if self.engine.zenflow:
                return self.engine._is_zenflow_update_boundary()
            else:
                return (self._micro_steps + 1) % self.engine.gradient_accumulation_steps() == 0
        else:
            return self._is_gradient_accumulation_boundary

    def set_gradient_accumulation_boundary(self, is_boundary):
        """
        Manually override the gradient accumulation boundary state.

        This is an optional feature and should be used with care. The state should be set
        before to the intended value before each forward/backward. The final forward/backward
        should have the boundary state set to True. This style allows client code to only call
        engine.step() once after all the gradient accumulation passes are complete.

        Example:
            engine.set_gradient_accumulation_boundary(False)
            for _ in range(gradient_accumulation_steps - 1):
                micro_batch = next(data_loader)
                loss = engine(micro_batch)
                engine.backward(loss)
            engine.set_gradient_accumulation_boundary(True)
            micro_batch = next(data_loader)
            loss = engine(micro_batch)
            engine.backward(loss)
            engine.step()

        Args:
            is_boundary: Are we at a gradient accumulation boundary or not?
        """
        self._is_gradient_accumulation_boundary = is_boundary
        self.engine.optimizer.is_gradient_accumulation_boundary = is_boundary

    def zero_grad(self):
        """
        Zero parameter gradients.
        """
        for param_name, param in self.engine.module.named_parameters():
            param.grad = None

    @contextmanager
    def no_sync(self):
        """
        Context manager to disable gradient reduction during backward pass.

        This context manager has the following effects on other DeepSpeed features:
        1. Incompatible with ZeRO stage 2/3 which rely on reduction for gradient partitioning.
        2. It is illegal to call engine.step() within the context manager.
        3. Tracking of gradient accumulation steps is disabled.
        """
        assert not self.engine.zero_optimization_partition_gradients(), \
            f"no_sync context manager is incompatible with gradient partitioning logic of ZeRO stage {self.engine.zero_optimization_stage()}"

        assert not self._inside_no_sync_ctxt, "no_sync context manager reentry is unsupported"

        self._inside_no_sync_ctxt = True
        try:
            yield
        finally:
            self._inside_no_sync_ctxt = False

    def _start_timers(self, timer_names):
        """
        Start named timers.

        Args:
            timer_names: List of timer names to start
        """
        for name in timer_names:
            self.engine.timers(name).start()

    def _stop_timers(self, timer_names):
        """
        Stop named timers.

        Args:
            timer_names: List of timer names to stop
        """
        record = self.is_gradient_accumulation_boundary() and \
            self.engine.flops_profiler_enabled() and \
                (self._global_steps >= self.engine.flops_profiler_profile_step())
        for name in timer_names:
            self.engine.timers(name).stop(record=record)

    def create_module_forward_pre_hook(self):
        """
        Create a forward pre-hook for the module to run forward prologue.

        Returns:
            Hook handle for the registered pre-hook
        """
        def _module_forward_pre_hook(module, inputs, kwargs):
            return self._forward_prologue(inputs, kwargs)

        return self.engine.module.register_forward_pre_hook(_module_forward_pre_hook, prepend=False, with_kwargs=True)

    def create_module_forward_post_hook(self):
        """
        Create a forward post-hook for the module to run forward epilogue.

        Returns:
            Hook handle for the registered post-hook
        """
        def _module_forward_post_hook(module, input, output):
            self._forward_epilogue()

        return self.engine.module.register_forward_hook(_module_forward_post_hook)

    def allreduce_gradients(self, bucket_size=500000000):
        """
        Perform gradient allreduce across data parallel ranks.

        Args:
            bucket_size: Size of the allreduce bucket for memory optimization
        """
        # Skip gradient reduction when DeepCompile is enabled
        # DeepCompile handles its own gradient reduction through compiled graph operations
        if self.engine.is_deepcompile_active():
            return

        # Pass (PP) gas boundary flag to optimizer (required for zero)
        self.engine.optimizer.is_gradient_accumulation_boundary = self.is_gradient_accumulation_boundary()
        # ZeRO stage >= 2 communicates during non gradient accumulation boundaries as well
        if self.engine.zero_optimization_partition_gradients():
            self.engine.optimizer.overlapping_partition_gradients_reduce_epilogue()

        # Communicate only at gradient accumulation boundaries
        elif self.is_gradient_accumulation_boundary():
            if self.engine.zero_optimization_stage() == ZeroStageEnum.optimizer_states and hasattr(
                    self.engine.optimizer, 'reduce_gradients'):
                self.engine.optimizer.reduce_gradients(pipeline_parallel=self.engine.pipeline_parallelism)
            else:
                grads = None
                self.engine.buffered_allreduce_fallback(grads=grads, elements_per_buffer=bucket_size)
        elif self.engine.zenflow:
            self.engine.optimizer.reduce_gradients(pipeline_parallel=self.engine.pipeline_parallelism)

    def get_global_grad_norm(self):
        """
        Get the global gradient norm from the last step.

        Returns:
            float: Global gradient norm value
        """
        return self._global_grad_norm

    def was_step_applied(self):
        """
        Check if the last step was applied (no overflow occurred).

        Returns:
            bool: True if step was applied, False if skipped due to overflow
        """
        return self._step_applied

    def get_skipped_steps(self):
        """
        Get the number of skipped steps due to gradient overflow.

        Returns:
            int: Number of skipped steps
        """
        return self._skipped_steps

    def reset_losses(self):
        """
        Reset the accumulated losses to None.
        """
        self._losses = None

    def get_accumulated_loss(self):
        """
        Get the accumulated loss value.

        Returns:
            The accumulated loss tensor or None if no losses accumulated
        """
        return self._losses
