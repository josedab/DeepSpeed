# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

"""
Gradient handling module for DeepSpeed engine.

This module handles gradient reduction, accumulation, and clipping operations.
"""

import torch
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

from deepspeed import comm as dist
from deepspeed.runtime.utils import clip_grad_norm_
from deepspeed.runtime.zero.config import ZeroStageEnum
from deepspeed.runtime.sparse_tensor import SparseTensor
from deepspeed.utils import groups
from deepspeed.utils import instrument_w_nvtx
from deepspeed.accelerator import get_accelerator
from deepspeed.moe.utils import is_moe_param

MEMORY_OPT_ALLREDUCE_SIZE = 500000000


def split_half_float_double_sparse(tensors):
    """
    Split tensors into buckets by dtype and sparsity.

    Args:
        tensors: List of tensors to split

    Returns:
        Tuple of (sparse_tensor_buckets, dense_tensor_buckets)
    """
    device_type = get_accelerator().device_name()
    supported_types = get_accelerator().supported_dtypes()

    for t in tensors:
        assert t.dtype in supported_types, f"attempting to reduce an unsupported grad type: {t.dtype}"

    sparse_tensor_buckets, dense_tensor_buckets = [], []
    for i, dtype in enumerate(supported_types):
        sparse_bucket, dense_bucket = [], []
        for t in tensors:
            if t.dtype == dtype:
                if isinstance(t, SparseTensor):
                    sparse_bucket.append(t)
                else:
                    dense_bucket.append(t)
        if sparse_bucket:
            sparse_tensor_buckets.append((dtype, sparse_bucket))
        if dense_bucket:
            dense_tensor_buckets.append((dtype, dense_bucket))
    return sparse_tensor_buckets, dense_tensor_buckets


class GradientHandler:
    """
    Handles gradient reduction, accumulation, and clipping for DeepSpeed engine.

    This class encapsulates all gradient-related operations including:
    - Gradient allreduce operations
    - Gradient clipping
    - Buffered allreduce fallback
    - Sparse tensor gradient handling
    """

    def __init__(self, engine):
        """
        Initialize the GradientHandler.

        Args:
            engine: The DeepSpeed engine instance
        """
        self.engine = engine
        self.flatten = _flatten_dense_tensors
        self.unflatten = _unflatten_dense_tensors

    @instrument_w_nvtx
    def allreduce_gradients(self, bucket_size=MEMORY_OPT_ALLREDUCE_SIZE):
        """
        Main gradient reduction method.

        Performs gradient allreduce operations based on the current optimization
        configuration (ZeRO stage, gradient accumulation boundaries, etc.).

        Args:
            bucket_size: Size of communication bucket for allreduce operations
        """
        engine = self.engine

        # Skip gradient reduction when DeepCompile is enabled
        # DeepCompile handles its own gradient reduction through compiled graph operations
        if engine.is_deepcompile_active():
            return

        # Pass (PP) gas boundary flag to optimizer (required for zero)
        engine.optimizer.is_gradient_accumulation_boundary = engine.is_gradient_accumulation_boundary()

        # ZeRO stage >= 2 communicates during non gradient accumulation boundaries as well
        if engine.zero_optimization_partition_gradients():
            engine.optimizer.overlapping_partition_gradients_reduce_epilogue()

        # Communicate only at gradient accumulation boundaries
        elif engine.is_gradient_accumulation_boundary():
            if engine.zero_optimization_stage() == ZeroStageEnum.optimizer_states and hasattr(
                    engine.optimizer, 'reduce_gradients'):
                engine.optimizer.reduce_gradients(pipeline_parallel=engine.pipeline_parallelism)
            else:
                grads = None
                self.buffered_allreduce_fallback(grads=grads, elements_per_buffer=bucket_size)
        elif engine.zenflow:
            engine.optimizer.reduce_gradients(pipeline_parallel=engine.pipeline_parallelism)

    def clip_fp32_gradients(self):
        """
        Clip gradients for FP32 training.

        Applies gradient clipping to all model parameters using the configured
        gradient clipping value.
        """
        engine = self.engine
        clip_grad_norm_(parameters=engine.module.parameters(),
                       max_norm=engine.gradient_clipping(),
                       mpu=engine.mpu)

    def buffered_allreduce_fallback(self, grads=None, elements_per_buffer=500000000):
        """
        Fallback allreduce method with buffering support.

        This method handles gradient reduction for both expert and non-expert
        parameters, with support for MoE (Mixture of Experts) layers.

        Args:
            grads: Optional list of gradients to reduce. If None, gradients
                   are collected from the model parameters.
            elements_per_buffer: Number of elements per communication buffer
        """
        engine = self.engine

        if grads is None:
            if hasattr(engine.optimizer, "get_grads_for_reduction"):
                # This is currently for BF16 optimizer
                non_expert_grads, expert_grads = engine.optimizer.get_grads_for_reduction()
            else:
                non_expert_grads, expert_grads = self._get_gradients_for_reduction()
        else:
            assert not engine.has_moe_layers, "attempting to reduce grads in unsupported way w.r.t. MoE"
            non_expert_grads = grads

        self._reduce_non_expert_gradients(non_expert_grads, elements_per_buffer)

        if engine.has_moe_layers:
            self._reduce_expert_gradients(expert_grads, elements_per_buffer)

    def _get_gradients_for_reduction(self):
        """
        Collect gradients from model parameters for reduction.

        Returns:
            Tuple of (non_expert_grads, expert_grads) where expert_grads is
            a dict keyed by expert group name for MoE models.
        """
        engine = self.engine
        non_expert_grads = []
        expert_grads = {}

        if engine.has_moe_layers:
            for key in engine.expert_data_parallel_group.keys():
                expert_grads[key] = []

        for param_name, param in engine.module.named_parameters():
            if not param.requires_grad:
                continue

            if param.grad is None:
                # In cases where there is an imbalance of empty grads across
                # ranks we must create empty grads, this will ensure that every
                # rank is reducing the same size. In some cases it may make
                # sense in the future to support the ability to average not
                # w.r.t. world size but with a different value.
                param.grad = torch.zeros(param.size(), dtype=param.dtype, device=param.device)

            grad_data = param.grad.data
            if param_name in engine.sparse_tensor_module_names or grad_data.is_sparse:
                # Call param.grad without data to avoid problem with setting of updated grads
                grad_data = SparseTensor(param.grad)

            if is_moe_param(param):
                expert_grads[param.group_name].append(grad_data)
            else:
                non_expert_grads.append(grad_data)

        return non_expert_grads, expert_grads

    def _reduce_non_expert_gradients(self, grads, elements_per_buffer):
        """
        Reduce gradients for non-expert parameters.

        Args:
            grads: List of gradient tensors
            elements_per_buffer: Number of elements per communication buffer
        """
        engine = self.engine
        split_sparse_tensor_buckets, split_dense_tensor_buckets = split_half_float_double_sparse(grads)

        if engine.pipeline_parallelism:
            dp_group = engine.mpu.get_data_parallel_group()
            dp_world_size = dist.get_world_size(dp_group)
        else:
            dp_group = groups._get_sequence_data_parallel_group()
            dp_world_size = dist.get_world_size(dp_group) / float(engine.sequence_parallel_size)

        for _, sparse_bucket_tuple in enumerate(split_sparse_tensor_buckets):
            if sparse_bucket_tuple:
                bucket_type, sparse_bucket = sparse_bucket_tuple
                self.sparse_allreduce_no_retain(sparse_bucket, dp_group=dp_group, dp_world_size=dp_world_size)

        for _, dense_bucket_tuple in enumerate(split_dense_tensor_buckets):
            if dense_bucket_tuple:
                bucket_type, dense_bucket = dense_bucket_tuple
                self.allreduce_no_retain(dense_bucket,
                                        dp_group=dp_group,
                                        numel_per_bucket=elements_per_buffer,
                                        dp_world_size=dp_world_size)

    def _reduce_expert_gradients(self, expert_grads, elements_per_buffer):
        """
        Reduce gradients for expert parameters in MoE models.

        Args:
            expert_grads: Dict of gradient lists keyed by expert group name
            elements_per_buffer: Number of elements per communication buffer
        """
        # to maintain the gradients value unaffected by ep_size setting,
        # utilize dp_world_size for allreduce average
        dp_world_size = dist.get_world_size(groups._get_data_parallel_group())

        for ep_name, expert_grads_group in expert_grads.items():
            ep_dp_group = groups._get_expert_data_parallel_group(ep_name)
            split_sparse_tensor_buckets, split_dense_tensor_buckets = split_half_float_double_sparse(
                expert_grads_group)

            for _, sparse_bucket_tuple in enumerate(split_sparse_tensor_buckets):
                if sparse_bucket_tuple:
                    bucket_type, sparse_bucket = sparse_bucket_tuple
                    self.sparse_allreduce_no_retain(sparse_bucket, dp_group=ep_dp_group, dp_world_size=dp_world_size)

            for _, dense_bucket_tuple in enumerate(split_dense_tensor_buckets):
                if dense_bucket_tuple:
                    bucket_type, dense_bucket = dense_bucket_tuple
                    # Separate between diff groups
                    self.allreduce_no_retain(dense_bucket,
                                            dp_group=ep_dp_group,
                                            numel_per_bucket=elements_per_buffer,
                                            dp_world_size=dp_world_size)

    def allreduce_bucket(self, bucket, dp_group, dp_world_size=None):
        """
        Perform allreduce on a bucket of tensors.

        Args:
            bucket: List of tensors to reduce
            dp_group: Data parallel process group
            dp_world_size: World size for data parallel group

        Returns:
            Flattened and allreduced tensor
        """
        engine = self.engine
        tensor = self.flatten(bucket)

        tensor_to_allreduce = tensor

        if engine.communication_data_type != tensor.dtype:
            tensor_to_allreduce = tensor.to(engine.communication_data_type)

        if dp_world_size is None:
            dp_world_size = dist.get_world_size(group=dp_group)

        if engine.postscale_gradients():
            if engine.gradient_predivide_factor() != 1.0:
                tensor_to_allreduce.mul_(1.0 / engine.gradient_predivide_factor())

            dist.all_reduce(tensor_to_allreduce, group=dp_group)
            if engine.gradient_average:
                if engine.gradient_predivide_factor() != dp_world_size:
                    tensor_to_allreduce.mul_(engine.gradient_predivide_factor() / dp_world_size)
        else:
            tensor_to_allreduce.mul_(1. / dp_world_size)
            dist.all_reduce(tensor_to_allreduce, group=dp_group)

        if engine.communication_data_type != tensor.dtype and tensor is not tensor_to_allreduce:
            tensor.copy_(tensor_to_allreduce)

        return tensor

    def allreduce_and_copy(self, small_bucket, dp_group, dp_world_size=None):
        """
        Perform allreduce and copy results back to original tensors.

        Args:
            small_bucket: List of tensors to reduce
            dp_group: Data parallel process group
            dp_world_size: World size for data parallel group
        """
        allreduced = self.allreduce_bucket(small_bucket, dp_group, dp_world_size)
        for buf, synced in zip(small_bucket, self.unflatten(allreduced, small_bucket)):
            buf.copy_(synced)

    def allreduce_no_retain(self, bucket, dp_group, numel_per_bucket=500000000, dp_world_size=None):
        """
        Perform allreduce without retaining intermediate results.

        Processes tensors in smaller buckets to manage memory usage.

        Args:
            bucket: List of tensors to reduce
            dp_group: Data parallel process group
            numel_per_bucket: Maximum number of elements per bucket
            dp_world_size: World size for data parallel group
        """
        small_bucket = []
        numel = 0
        for tensor in bucket:
            small_bucket.append(tensor)
            numel = numel + tensor.numel()
            if numel > numel_per_bucket:
                self.allreduce_and_copy(small_bucket, dp_group, dp_world_size)
                small_bucket = []
                numel = 0
        if len(small_bucket) > 0:
            self.allreduce_and_copy(small_bucket, dp_group, dp_world_size)

    def sparse_allreduce_no_retain(self, bucket, dp_group, dp_world_size=None):
        """
        Perform allreduce for sparse tensors without retaining intermediate results.

        Args:
            bucket: List of sparse tensors to reduce
            dp_group: Data parallel process group
            dp_world_size: World size for data parallel group
        """
        allreduced_sparses = self.sparse_allreduce_bucket(bucket, dp_group, dp_world_size)
        # Densify sparse tensor and copy back to original location
        for tensor in allreduced_sparses:
            if tensor.is_sparse:
                tensor.orig_dense_tensor.data = tensor.to_coo_tensor()
            else:
                tensor.orig_dense_tensor.copy_(tensor.to_dense())

    def sparse_allreduce_bucket(self, bucket, dp_group, dp_world_size=None):
        """
        Perform allreduce on a bucket of sparse tensors.

        Args:
            bucket: List of sparse tensors
            dp_group: Data parallel process group
            dp_world_size: World size for data parallel group

        Returns:
            List of allreduced sparse tensors
        """
        sparse_list = []
        for sparse in bucket:
            sparse_list.append(self.sparse_allreduce(sparse, dp_group, dp_world_size))
        return sparse_list

    def sparse_allreduce(self, sparse, dp_group, dp_world_size=None):
        """
        Perform allreduce on a single sparse tensor.

        Args:
            sparse: Sparse tensor to reduce
            dp_group: Data parallel process group
            dp_world_size: World size for data parallel group

        Returns:
            Allreduced sparse tensor
        """
        engine = self.engine
        original_data_type = sparse.values.dtype

        if engine.communication_data_type != sparse.values.dtype:
            if engine.communication_data_type in (torch.float16, torch.bfloat16):
                indices = sparse.indices.to(torch.int32)
            else:
                indices = sparse.indices
            values = sparse.values.to(engine.communication_data_type)
        else:
            indices = sparse.indices
            values = sparse.values

        if dp_world_size is None:
            dp_world_size = dist.get_world_size(group=dp_group)

        if engine.postscale_gradients():
            if engine.gradient_average:
                values.mul_(engine.gradient_predivide_factor() / (dp_world_size))
        else:
            values.mul_(1. / (dp_world_size))

        indices_device_list = self.sparse_all_gather(indices, dp_group)
        values_device_list = self.sparse_all_gather(values, dp_group)

        sparse.indices = torch.cat(indices_device_list).to(torch.long)
        sparse.values = torch.cat(values_device_list).to(original_data_type)
        return sparse

    def sparse_all_gather(self, value, dp_group):
        """
        All-gather operation for sparse tensor values.

        Args:
            value: Tensor to gather
            dp_group: Data parallel process group

        Returns:
            List of gathered tensors from all ranks
        """
        engine = self.engine
        my_size = torch.LongTensor([value.size()[0]]).to(engine.device)
        all_sizes = self.all_gather_scalar(my_size, dp_group)
        max_size = torch.cat(all_sizes).max()
        fill_size = max_size - my_size

        assert value.dim() in [1, 2]
        if value.dim() == 1:
            if fill_size > 0:
                value = torch.cat([value, value.new_empty(fill_size)])
            tensor_list = [value.new_empty(max_size) for _ in range(dist.get_world_size(group=dp_group))]
        else:
            if fill_size > 0:
                value = torch.cat([value, value.new_empty(fill_size, value.size()[1])])
            tensor_list = [
                value.new_empty(max_size,
                               value.size()[1]) for _ in range(dist.get_world_size(group=dp_group))
            ]

        dist.all_gather(tensor_list, value, group=dp_group)
        tensors = []
        for dev_idx, t in enumerate(tensor_list):
            size = all_sizes[dev_idx][0]
            tensors.append(t.index_select(0, torch.arange(size, dtype=torch.long, device=engine.device)))

        return tensors

    def all_gather_scalar(self, value, dp_group):
        """
        All-gather operation for scalar values.

        Args:
            value: Scalar tensor to gather
            dp_group: Data parallel process group

        Returns:
            List of gathered scalar tensors from all ranks
        """
        tensor_list = [value.new_zeros(value.size()) for _ in range(dist.get_world_size(group=dp_group))]
        dist.all_gather(tensor_list, value, group=dp_group)
        return tensor_list
