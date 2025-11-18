# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

"""
Monitoring module for DeepSpeed engine modularization.

This module handles monitoring, metrics, and timing functionality for the DeepSpeed engine.
"""

from deepspeed.utils.timer import (NoopTimer, ThroughputTimer, SynchronizedWallClockTimer,
    FORWARD_MICRO_TIMER, BACKWARD_MICRO_TIMER, BACKWARD_INNER_MICRO_TIMER, BACKWARD_REDUCE_MICRO_TIMER,
    STEP_MICRO_TIMER, FORWARD_GLOBAL_TIMER, BACKWARD_GLOBAL_TIMER, BACKWARD_INNER_GLOBAL_TIMER,
    BACKWARD_REDUCE_GLOBAL_TIMER, STEP_GLOBAL_TIMER)
from deepspeed.utils import logger, log_dist


class EngineTimers(object):
    """Wallclock timers for DeepSpeedEngine"""

    def __init__(self, enable_micro_timers, enable_global_timers):
        self.forward_timers = []
        self.backward_timers = []
        self.backward_inner_timers = []
        self.backward_reduce_timers = []
        self.step_timers = []
        self.global_timers = []
        self.micro_timers = []

        if enable_micro_timers:
            self.forward_timers += [FORWARD_MICRO_TIMER]
            self.backward_timers += [BACKWARD_MICRO_TIMER]
            self.backward_inner_timers += [BACKWARD_INNER_MICRO_TIMER]
            self.backward_reduce_timers += [BACKWARD_REDUCE_MICRO_TIMER]
            self.step_timers += [STEP_MICRO_TIMER]
            self.micro_timers += [
                FORWARD_MICRO_TIMER, BACKWARD_MICRO_TIMER, BACKWARD_INNER_MICRO_TIMER, BACKWARD_REDUCE_MICRO_TIMER,
                STEP_MICRO_TIMER
            ]

        if enable_global_timers:
            self.forward_timers += [FORWARD_GLOBAL_TIMER]
            self.backward_timers += [BACKWARD_GLOBAL_TIMER]
            self.backward_inner_timers += [BACKWARD_INNER_GLOBAL_TIMER]
            self.backward_reduce_timers += [BACKWARD_REDUCE_GLOBAL_TIMER]
            self.step_timers += [STEP_GLOBAL_TIMER]
            self.global_timers += [
                FORWARD_GLOBAL_TIMER, BACKWARD_GLOBAL_TIMER, BACKWARD_INNER_GLOBAL_TIMER, BACKWARD_REDUCE_GLOBAL_TIMER,
                STEP_GLOBAL_TIMER
            ]


class MonitoringManager:
    """
    Manages monitoring, metrics, and timing functionality for the DeepSpeed engine.

    This class encapsulates all monitoring-related operations including:
    - Timer management (start/stop)
    - Monitor event writing
    - Progress reporting
    - Flops profiler management
    """

    def __init__(self, engine):
        """
        Initialize the MonitoringManager.

        Args:
            engine: The DeepSpeedEngine instance to monitor
        """
        self.engine = engine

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
        record = self.engine.is_gradient_accumulation_boundary() and \
            self.engine.flops_profiler_enabled() and \
                (self.engine.global_steps >= self.engine.flops_profiler_profile_step())
        for name in timer_names:
            self.engine.timers(name).stop(record=record)

    def _write_monitor(self, metric_name=None, value=None):
        """
        Write monitor events.

        If metric_name and value are provided, writes a single custom metric event.
        Otherwise, writes the standard timing summary events.

        Args:
            metric_name: Optional name of the metric to write
            value: Optional value for the metric
        """
        if self.engine.global_rank == 0:
            if metric_name is not None and value is not None:
                # Write a single custom metric
                self.engine.summary_events = [(
                    metric_name,
                    value,
                    self.engine.global_samples,
                )]
            else:
                # Write standard timing summary events
                self.engine.summary_events = [
                    (
                        "Train/Samples/elapsed_time_ms_forward",
                        self.engine.timers(FORWARD_GLOBAL_TIMER).elapsed(reset=False),
                        self.engine.global_samples,
                    ),
                    (
                        "Train/Samples/elapsed_time_ms_backward",
                        self.engine.timers(BACKWARD_GLOBAL_TIMER).elapsed(reset=False),
                        self.engine.global_samples,
                    ),
                    (
                        "Train/Samples/elapsed_time_ms_backward_inner",
                        self.engine.timers(BACKWARD_INNER_GLOBAL_TIMER).elapsed(reset=False),
                        self.engine.global_samples,
                    ),
                    (
                        "Train/Samples/elapsed_time_ms_backward_allreduce",
                        self.engine.timers(BACKWARD_REDUCE_GLOBAL_TIMER).elapsed(reset=False),
                        self.engine.global_samples,
                    ),
                    (
                        "Train/Samples/elapsed_time_ms_step",
                        self.engine.timers(STEP_GLOBAL_TIMER).elapsed(reset=False),
                        self.engine.global_samples,
                    ),
                ]
            self.engine.monitor.write_events(self.engine.summary_events)

    def _report_progress(self, step):
        """
        Report training progress.

        Args:
            step: Current training step
        """
        lr = self.engine.get_lr()
        mom = self.engine.get_mom()
        log_dist(f"step={step}, skipped={self.engine.skipped_steps}, lr={lr}, mom={mom}", ranks=[0])

    def write_train_loss(self, loss):
        """
        Write training loss to monitor.

        Args:
            loss: The loss value to write
        """
        if self.engine.monitor.enabled:
            if self.engine.is_gradient_accumulation_boundary():
                if self.engine.global_rank == 0:
                    self.engine.summary_events = [(
                        "Train/Samples/train_loss",
                        loss.item() if hasattr(loss, 'item') else loss,
                        self.engine.global_samples,
                    )]
                    self.engine.monitor.write_events(self.engine.summary_events)

    def write_learning_rate(self):
        """
        Write learning rate and related metrics to monitor.
        """
        if self.engine.monitor.enabled:
            if self.engine.is_gradient_accumulation_boundary():
                if self.engine.global_rank == 0:
                    self.engine.summary_events = [("Train/Samples/lr", self.engine.get_lr()[0], self.engine.global_samples)]

                    if self.engine.fp16_enabled() and hasattr(self.engine.optimizer, "cur_scale"):
                        self.engine.summary_events.append((
                            "Train/Samples/loss_scale",
                            self.engine.optimizer.cur_scale,
                            self.engine.global_samples,
                        ))

                    if (self.engine.eigenvalue_enabled()
                            and not self.engine.gas_boundary_ctr % self.engine.eigenvalue_gas_boundary_resolution()):
                        ev_values = self.engine.block_eigenvalue.values()
                        for i in range(len(ev_values)):
                            self.engine.summary_events.append((
                                f"Train/Eigenvalues/ModelBlockParam_{i}",
                                self.engine.ev_values[i][0],
                                self.engine.global_samples,
                            ))
                    self.engine.monitor.write_events(self.engine.summary_events)

    def log_timers(self):
        """
        Log timer information for wall clock breakdown.
        """
        if self.engine.wall_clock_breakdown():
            # Log micro timing and reset
            self.engine.timers.log(names=self.engine.engine_timers.micro_timers, memory_breakdown=self.engine.memory_breakdown())

        if self.engine.wall_clock_breakdown() or self.engine.flops_profiler_enabled():
            # Log global timing and reset
            if self.engine.is_gradient_accumulation_boundary():
                if self.engine.monitor.enabled:
                    self._write_monitor()

                if self.engine.has_moe_layers:
                    fwd_time = self.engine.timers(FORWARD_GLOBAL_TIMER).elapsed(reset=False)
                    self.print_forward_breakdown(fwd_time=fwd_time)

                self.engine.timers.log(self.engine.engine_timers.global_timers)

    def print_forward_breakdown(self, fwd_time):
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

        for layer in self.engine.moe_layers:
            moe_time += layer.time_moe
            falltoall += layer.time_falltoall
            salltoall += layer.time_salltoall

        log_dist(
            f"time (ms) | fwd: {fwd_time:.2f} (fwd_moe: {moe_time:.2f}, 1st_a2a: {falltoall:.2f}, 2nd_a2a: {salltoall:.2f}, top_k: {gate_time:.2f})",
            ranks=[0])

    def handle_flops_profiler(self, flops_profiler_active):
        """
        Handle flops profiler operations at the end of a step.

        Args:
            flops_profiler_active: Whether the flops profiler is active for this step
        """
        if flops_profiler_active:
            if self.engine.autotuning_enabled():
                self.engine.flops = self.engine.flops_profiler.get_total_flops() * 3
                self.engine.fwd_duration = self.engine.flops_profiler.get_total_duration()
            else:
                self.engine.flops_profiler.print_model_profile(
                    profile_step=self.engine.global_steps,
                    module_depth=self.engine.flops_profiler_module_depth(),
                    top_modules=self.engine.flops_profiler_top_modules(),
                    detailed=self.engine.flops_profiler_detailed(),
                    output_file=self.engine.flops_profiler_output_file(),
                )
            self.engine.flops_profiler.end_profile()

    def start_flops_profiler(self):
        """
        Start the flops profiler if conditions are met.

        Returns:
            bool: Whether the flops profiler was started/is active
        """
        flops_profiler_active = (self.engine.flops_profiler_enabled()
                                 and self.engine.global_steps == self.engine.flops_profiler_profile_step()
                                 and self.engine.is_gradient_accumulation_boundary())

        if flops_profiler_active:
            self.engine.flops_profiler.start_profile()

        return flops_profiler_active

    def get_timer_means(self, timer_names, reset=False):
        """
        Get mean values for specified timers.

        Args:
            timer_names: List of timer names to get means for
            reset: Whether to reset the timers after getting means

        Returns:
            dict: Dictionary of timer name to mean value
        """
        return self.engine.timers.get_mean(timer_names, reset=reset)

    def is_monitor_enabled(self):
        """
        Check if monitoring is enabled.

        Returns:
            bool: Whether monitoring is enabled
        """
        return self.engine.monitor.enabled

    def elapsed_time(self, timer_name, reset=False):
        """
        Get elapsed time for a specific timer.

        Args:
            timer_name: Name of the timer
            reset: Whether to reset the timer

        Returns:
            float: Elapsed time in milliseconds
        """
        return self.engine.timers(timer_name).elapsed(reset=reset)
