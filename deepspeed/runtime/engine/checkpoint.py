# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

"""
Checkpoint management module for DeepSpeed engine modularization.

This module handles all checkpoint save/load operations for the DeepSpeed engine,
including ZeRO optimizer checkpoints and MoE expert checkpoints.
"""

import os
import re
import stat
import hashlib
import torch
from collections import OrderedDict, defaultdict
from shutil import copyfile

from deepspeed import comm as dist
from deepspeed.utils import logger, log_dist
from deepspeed.utils import groups
from deepspeed.checkpoint.constants import (
    OPTIMIZER_STATE_DICT, FROZEN_PARAM_FRAGMENTS, PARAM_SHAPES,
    BUFFER_NAMES, FROZEN_PARAM_SHAPES
)
from deepspeed.checkpoint.utils import clone_tensors_for_torch_save
from deepspeed.checkpoint.ds_to_universal import dp_index_to_str
from deepspeed.runtime.checkpoint_engine import CheckpointCommitInfo, TorchCheckpointEngine
from deepspeed.runtime.constants import BFLOAT16, FP16
from deepspeed.runtime.zero.config import ZeroStageEnum
from deepspeed.runtime.zero.utils import ZeRORuntimeException
from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
from deepspeed.runtime.data_pipeline.data_routing.helper import remove_random_ltd_state_dict
from deepspeed.moe.layer import MoE
from deepspeed import __version__ as version
import deepspeed


class CheckpointManager:
    """
    Manages checkpoint save/load operations for the DeepSpeed engine.

    This class encapsulates all checkpoint-related operations including:
    - Saving and loading training checkpoints
    - Managing checkpoint naming and paths
    - Handling ZeRO optimizer checkpoints
    - Handling MoE expert checkpoints
    - State dict operations
    """

    def __init__(self, engine):
        """
        Initialize the CheckpointManager.

        Args:
            engine: The DeepSpeedEngine instance that owns this checkpoint manager
        """
        self.engine = engine

    def save_checkpoint(self, save_dir, tag=None, client_state={}, save_latest=True, exclude_frozen_parameters=False):
        """
        Save training checkpoint.

        Arguments:
            save_dir: Required. Directory for saving the checkpoint
            tag: Optional. Checkpoint tag used as a unique identifier for the checkpoint,
                global step is used if not provided. Tag name must be the same across all ranks.
            client_state: Optional. State dictionary used for saving required training states
                in the client code.
            save_latest: Optional. Save a file 'latest' pointing to the latest saved checkpoint.
            exclude_frozen_parameters: Optional. Exclude frozen parameters from checkpointed state.

        Important: all processes must call this method and not just the process with rank 0. It is
        because each process needs to save its master weights and scheduler+optimizer states. This
        method will hang waiting to synchronize with other processes if it's called just for the
        process with rank 0.

        Returns:
            bool: True if checkpoint was saved successfully
        """
        if self._optimizer_has_ckpt_event_prologue():
            # Custom preparation for checkpoint save, if applicable
            self.engine.optimizer.checkpoint_event_prologue()

        rank = self.engine.local_rank if self.engine.use_node_local_storage() else self.engine.global_rank

        # Ensure save_dir directory exists
        if rank == 0:
            self.engine.checkpoint_engine.makedirs(save_dir, exist_ok=True)
        dist.barrier()

        if tag is None:
            tag = f"global_step{self.engine.global_steps}"

        # Ensure tag is a string
        tag = str(tag)
        commit_info = CheckpointCommitInfo(tag=tag, save_dir=save_dir, save_latest=save_latest)

        self.engine.checkpoint_engine.create(commit_info)

        # Ensure checkpoint tag is consistent across ranks
        self._checkpoint_tag_validation(tag)

        if self.engine.has_moe_layers:
            self.engine.save_non_zero_checkpoint = False
            self._create_checkpoint_file(save_dir, tag, False)
            self._save_moe_checkpoint(save_dir,
                                      tag,
                                      client_state=client_state,
                                      exclude_frozen_parameters=exclude_frozen_parameters)

        # We distribute the task of saving layer checkpoint files among
        # data parallel instances, so all procs should call _save_checkpoint.
        # All procs then call module_state_dict(), but only procs of data
        # parallel rank 0 save the general model params.
        if not self.engine.has_moe_layers:
            self._create_checkpoint_file(save_dir, tag, False)
            self._save_checkpoint(save_dir,
                                  tag,
                                  client_state=client_state,
                                  exclude_frozen_parameters=exclude_frozen_parameters)

        if self.engine.save_zero_checkpoint:
            self._create_zero_checkpoint_files(save_dir, tag)
            self._save_zero_checkpoint(save_dir, tag)

        if self.engine.zero_nvme_offload_optimizer():
            from shutil import copytree, disk_usage
            rank_dir = "rank" + dp_index_to_str(rank)
            offload_dir = self.engine.optimizer.optimizer_swapper.swap_folder
            offload_ckpt_dir = os.path.join(save_dir, tag, "offloaded_tensors", rank_dir)
            _, _, free = disk_usage(save_dir)
            logger.info(
                f"Copying NVMe offload files from {offload_dir} to {offload_ckpt_dir}, {free / 1e9:,.2f} GB free on target filesystem..."
            )
            copytree(offload_dir,
                     offload_ckpt_dir,
                     ignore=lambda _, dir_list: list(filter(lambda x: 'gradient' in x, dir_list)),
                     dirs_exist_ok=False)
            _, _, free = disk_usage(save_dir)
            logger.info(f"Copying complete! {free / 1e9:,.2f} GB free on target filesystem")

        if self._optimizer_has_ckpt_event_epilogue():
            self.engine.optimizer.checkpoint_event_epilogue()

        # Save latest checkpoint tag
        if not self.engine.checkpoint_engine.is_decoupled():
            self.engine.checkpoint_engine.commit(tag)
            if save_latest and self.engine.global_rank == 0:
                with open(os.path.join(save_dir, 'latest'), 'w') as fd:
                    fd.write(tag)

        dist.barrier()

        return True

    def load_checkpoint(self,
                        load_dir,
                        tag=None,
                        load_module_strict=True,
                        load_optimizer_states=True,
                        load_lr_scheduler_states=True,
                        load_module_only=False,
                        custom_load_fn=None):
        """
        Load training checkpoint.

        Arguments:
            load_dir: Required. Directory to load the checkpoint from
            tag: Checkpoint tag used as a unique identifier for checkpoint,
                if not provided will attempt to load tag in 'latest' file
            load_module_strict: Optional. Boolean to strictly enforce that the keys
                in state_dict of module and checkpoint match.
            load_optimizer_states: Optional. Boolean to load the training optimizer states
                from Checkpoint. Ex. ADAM's momentum and variance
            load_lr_scheduler_states: Optional. Boolean to add the learning rate scheduler
                states from Checkpoint.
            load_module_only: Optional. Boolean to load only the model weights from the checkpoint.
                Ex. warmstarting.
            custom_load_fn: Optional. Custom model load function.

        Returns:
            A tuple of ``load_path`` and ``client_state``.
            *``load_path``: Path of the loaded checkpoint. ``None`` if loading the checkpoint failed.
            *``client_state``: State dictionary used for loading required training states
                in the client code.

        Important: under ZeRO3, one cannot load checkpoint with ``engine.load_checkpoint()`` right
        after ``engine.save_checkpoint()``. It is because ``engine.module`` is partitioned, and
        ``load_checkpoint()`` wants a pristine model. If insisting to do so, please reinitialize engine
        before ``load_checkpoint()``.
        """
        if tag is None:
            latest_tag = "latest_universal" if self.engine.load_universal_checkpoint() else "latest"
            latest_path = os.path.join(load_dir, latest_tag)
            if os.path.isfile(latest_path):
                with open(latest_path, "r") as fd:
                    tag = fd.read().strip()
            else:
                if self.engine.load_universal_checkpoint():
                    raise ValueError(f'Invalid for universal checkpoint: {latest_path} does not exist')
                else:
                    logger.warning(
                        f"Unable to find latest file at {latest_path}, if trying to load latest "
                        "checkpoint please ensure this file exists or pass an explicit checkpoint tag when loading a checkpoint."
                    )
                    return None, None

        if self._optimizer_has_ckpt_event_prologue():
            # Prepare for checkpoint load by ensuring all parameters are partitioned
            self.engine.optimizer.checkpoint_event_prologue()

        load_path, client_states = self._load_checkpoint(load_dir,
                                                         tag,
                                                         load_module_strict=load_module_strict,
                                                         load_optimizer_states=load_optimizer_states,
                                                         load_lr_scheduler_states=load_lr_scheduler_states,
                                                         load_module_only=load_module_only,
                                                         custom_load_fn=custom_load_fn)

        load_zero_checkpoint = load_path is not None and self.engine.zero_optimization()
        if load_zero_checkpoint and not self.engine.zero_nvme_offload_optimizer():
            if (load_optimizer_states and not load_module_only) or self.engine.load_universal_checkpoint():
                success = self._load_zero_checkpoint(load_dir, tag, load_optimizer_states=load_optimizer_states)
            else:
                success = False
            if not success:
                self.engine.optimizer._restore_from_bit16_weights()

        if self.engine.zero_nvme_offload_optimizer():
            from shutil import copytree, disk_usage
            rank = self.engine.local_rank if self.engine.use_node_local_storage() else self.engine.global_rank
            rank_dir = "rank" + dp_index_to_str(rank)
            offload_dir = self.engine.optimizer.optimizer_swapper.swap_folder
            offload_ckpt_dir = os.path.join(load_dir, tag, "offloaded_tensors", rank_dir)
            _, _, free = disk_usage(offload_dir)
            logger.info(
                f"Copying NVMe offload checkpoint from {offload_ckpt_dir} to {offload_dir}, {free / 1e9:,.2f} GB free on target filesystem..."
            )
            copytree(offload_ckpt_dir, offload_dir, dirs_exist_ok=True)
            _, _, free = disk_usage(offload_dir)
            logger.info(f"Copying complete! {free / 1e9:,.2f} GB free on target filesystem")
            self.engine.optimizer.reset_swap_buffers()

        if self._optimizer_has_ckpt_event_epilogue():
            self.engine.optimizer.checkpoint_event_epilogue()

        if self.engine.load_universal_checkpoint() and not self.engine.zero_optimization_partition_weights():
            self.engine.optimizer.update_lp_params()

        return load_path, client_states

    # -------------------------------------------------------------------------
    # Checkpoint path generation methods
    # -------------------------------------------------------------------------

    def _get_ckpt_name(self, checkpoints_path, tag, mp_placeholder=None, pp_placeholder=None):
        """
        Get the checkpoint file name.

        Args:
            checkpoints_path: Base path for checkpoints
            tag: Checkpoint tag
            mp_placeholder: Optional model parallel rank placeholder for glob patterns
            pp_placeholder: Optional pipeline parallel rank placeholder

        Returns:
            str: Full path to the checkpoint file
        """
        if mp_placeholder is not None:
            mp_rank_str = mp_placeholder
        else:
            mp_rank = 0 if self.engine.mpu is None else self.engine.mpu.get_model_parallel_rank()
            mp_rank_str = f"{mp_rank:02d}"

        if self.engine.zero_optimization_partition_weights():
            if pp_placeholder is not None:
                pp_rank = pp_placeholder
            else:
                pp_rank = dist.get_rank(group=self.engine.optimizer.dp_process_group)

            filename = "zero_pp_rank_{}".format(pp_rank)
            ckpt_name = os.path.join(
                checkpoints_path,
                str(tag),
                f"{filename}_mp_rank_{mp_rank_str}_model_states.pt",
            )
        else:
            ckpt_name = os.path.join(
                checkpoints_path,
                str(tag),
                "mp_rank_" + mp_rank_str + "_model_states.pt",
            )
        return ckpt_name

    def _get_zero_ckpt_name(self, checkpoints_path, tag):
        """
        Get the ZeRO checkpoint file name.

        Args:
            checkpoints_path: Base path for checkpoints
            tag: Checkpoint tag

        Returns:
            str: Full path to the ZeRO checkpoint file
        """
        mp_rank = 0 if self.engine.mpu is None else self.engine.mpu.get_model_parallel_rank()
        pp_rank = dist.get_rank(group=self.engine.optimizer.dp_process_group)
        bf16_mode = self.engine.bfloat16_enabled()
        return self._get_rank_zero_ckpt_name(checkpoints_path, tag, mp_rank, pp_rank, bf16_mode)

    def _get_zero_ckpt_prefix(self, dp_rank, bf16_mode):
        """
        Get the ZeRO checkpoint file prefix.

        Args:
            dp_rank: Data parallel rank
            bf16_mode: Whether bfloat16 is enabled

        Returns:
            str: Checkpoint file prefix
        """
        return f'{"bf16_" if bf16_mode else ""}zero_pp_rank_{dp_rank}'

    def _get_rank_zero_ckpt_name(self, checkpoints_path, tag, mp_rank, dp_rank, bf16_mode):
        """
        Get the ZeRO checkpoint file name for a specific rank.

        Args:
            checkpoints_path: Base path for checkpoints
            tag: Checkpoint tag
            mp_rank: Model parallel rank
            dp_rank: Data parallel rank
            bf16_mode: Whether bfloat16 is enabled

        Returns:
            str: Full path to the ZeRO checkpoint file
        """
        file_prefix = self._get_zero_ckpt_prefix(dp_rank, bf16_mode=bf16_mode)
        zero_ckpt_name = os.path.join(
            checkpoints_path,
            str(tag),
            f"{file_prefix}_mp_rank_{mp_rank:02d}_optim_states.pt",
        )
        return zero_ckpt_name

    def _get_optimizer_ckpt_name(self, checkpoints_path, tag, expp_rank):
        """
        Get the optimizer checkpoint file name for MoE models.

        Args:
            checkpoints_path: Base path for checkpoints
            tag: Checkpoint tag
            expp_rank: Expert parallel rank

        Returns:
            str: Full path to the optimizer checkpoint file
        """
        mp_rank = 0 if self.engine.mpu is None else self.engine.mpu.get_model_parallel_rank()
        ckpt_name = os.path.join(checkpoints_path, str(tag),
                                 f'expp_rank_{expp_rank}_mp_rank_{mp_rank:02d}_optim_states.pt')
        return ckpt_name

    @staticmethod
    def _get_expert_ckpt_name(checkpoints_path, layer_id, expert_id, tag, mpu=None):
        """
        Get the expert checkpoint file name for MoE models.

        Args:
            checkpoints_path: Base path for checkpoints
            layer_id: MoE layer ID (-1 for old checkpoint format)
            expert_id: Global expert ID
            tag: Checkpoint tag
            mpu: Model parallel unit

        Returns:
            str: Full path to the expert checkpoint file
        """
        mp_rank = 0 if mpu is None else mpu.get_model_parallel_rank()
        if layer_id <= -1:
            # Used to support old checkpoint loading
            ckpt_name = os.path.join(checkpoints_path, '' if tag is None else str(tag),
                                     f'expert_{expert_id}_mp_rank_{mp_rank:02d}_model_states.pt')
        else:
            # Used to support new checkpoint loading
            ckpt_name = os.path.join(checkpoints_path, '' if tag is None else str(tag),
                                     f'layer_{layer_id}_expert_{expert_id}_mp_rank_{mp_rank:02d}_model_states.pt')
        return ckpt_name

    def _get_all_ckpt_names(self, checkpoints_path, tag):
        """
        Get all checkpoint file names for the given path and tag.

        Args:
            checkpoints_path: Base path for checkpoints
            tag: Checkpoint tag

        Returns:
            list: List of checkpoint file paths
        """
        import glob
        ckpt_file_pattern = self._get_ckpt_name(checkpoints_path,
                                                tag,
                                                mp_placeholder="*",
                                                pp_placeholder="0" if self.engine.load_universal_checkpoint() else None)
        ckpt_files = glob.glob(ckpt_file_pattern)
        ckpt_files.sort()
        return ckpt_files

    # -------------------------------------------------------------------------
    # ZeRO checkpoint handling methods
    # -------------------------------------------------------------------------

    def _save_zero_checkpoint(self, save_path, tag):
        """
        Save ZeRO optimizer checkpoint.

        Args:
            save_path: Directory to save the checkpoint
            tag: Checkpoint tag
        """
        zero_checkpoint_name = self._get_zero_ckpt_name(save_path, tag)
        zero_sd = dict(optimizer_state_dict=self.engine.optimizer.state_dict(),
                       ds_config=self.engine.config,
                       ds_version=version)
        self.engine.checkpoint_engine.save(zero_sd, zero_checkpoint_name)

        if self.engine.global_rank == 0:
            self._copy_recovery_script(save_path)
        ckpt_type = 'zero' if self.engine.zero_optimization() else 'bf16_zero'

    def _load_zero_checkpoint(self, load_dir, tag, load_optimizer_states=True):
        """
        Load ZeRO optimizer checkpoint.

        Args:
            load_dir: Directory to load the checkpoint from
            tag: Checkpoint tag
            load_optimizer_states: Whether to load optimizer states

        Returns:
            bool: True if checkpoint was loaded successfully
        """
        load_serial = None
        # When use loading checkpoint serial, checkpoint loading start from local rank 0,
        # all other local rank would be paused, waiting for its rank-1 peer ready and its notification.
        if self.engine._config.zero_config.pipeline_loading_checkpoint:
            assert self.engine.zero_optimization_stage(
            ) == ZeroStageEnum.weights, "Only stage3 support for pipeline checkpoint loading"
            load_serial = torch.zeros(1).to(self.engine.device)
            if dist.get_local_rank() != 0:
                dist.recv(tensor=load_serial, src=dist.get_rank() - 1)

        if self.engine.load_universal_checkpoint():
            zero_sd_list = None
            checkpoint_folder = f'{os.path.join(load_dir, tag)}'
        else:
            if load_optimizer_states and self.engine.seq_dp_world_size != self.engine.loaded_checkpoint_dp_world_size:
                raise ZeRORuntimeException("The checkpoint being loaded used a DP "
                    f"world size of {self.engine.loaded_checkpoint_dp_world_size} but the "
                    f"current world size is {self.engine.seq_dp_world_size}. Automatic adjustment "
                    "of ZeRO's optimizer state partitioning with a new world size is not "
                    "currently supported.")
            checkpoint_folder = None
            zero_sd_list = self._get_all_zero_checkpoints(load_dir, tag)
            if zero_sd_list is None:
                return False

        param_shapes = self._get_zero_param_shapes()
        self.engine.optimizer.load_state_dict(state_dict_list=zero_sd_list,
                                              load_optimizer_states=load_optimizer_states,
                                              load_from_fp32_weights=self.engine.zero_load_from_fp32_weights(),
                                              checkpoint_folder=checkpoint_folder,
                                              load_serial=load_serial,
                                              param_shapes=param_shapes)

        if self.engine.load_universal_checkpoint():
            logger.info(f'loaded universal zero checkpoints from {checkpoint_folder} for rank {self.engine.global_rank}')
        else:
            logger.info(f"loading {len(zero_sd_list)} zero partition checkpoints for rank {self.engine.global_rank}")
        return True

    def _get_all_zero_checkpoints(self, load_dir, tag):
        """
        Get all ZeRO checkpoint state dicts for loading.

        Args:
            load_dir: Directory to load checkpoints from
            tag: Checkpoint tag

        Returns:
            list: List of ZeRO optimizer state dicts, or None if not found
        """
        for bf16_mode in [self.engine.bfloat16_enabled(), not self.engine.bfloat16_enabled()]:
            zero_ckpt_names = self._get_all_zero_checkpoint_names(load_dir, tag, bf16_mode)
            if zero_ckpt_names is not None:
                # Warn if loading checkpoint of different bit16 type
                if bf16_mode is not self.engine.bfloat16_enabled():
                    checkpoint_bit16 = BFLOAT16 if bf16_mode else FP16
                    engine_bit16 = BFLOAT16 if self.engine.bfloat16_enabled() else FP16
                    logger.warning(f'Loading {checkpoint_bit16} zero checkpoints into {engine_bit16} training engine')
                return self._get_all_zero_checkpoint_state_dicts(zero_ckpt_names)

        return None

    def _get_all_zero_checkpoint_names(self, load_dir, tag, bf16_mode):
        """
        Get all ZeRO checkpoint file names.

        Args:
            load_dir: Directory to load checkpoints from
            tag: Checkpoint tag
            bf16_mode: Whether to look for bfloat16 checkpoints

        Returns:
            list: List of checkpoint file paths
        """
        mp_rank = 0 if self.engine.mpu is None else self.engine.mpu.get_model_parallel_rank()
        zero_ckpt_names = self._get_mp_rank_zero_checkpoint_names(load_dir=load_dir,
                                                                  tag=tag,
                                                                  mp_rank=mp_rank,
                                                                  dp_world_size=self.engine.loaded_checkpoint_dp_world_size,
                                                                  bf16_mode=bf16_mode)
        for i, ckpt_name in enumerate(zero_ckpt_names):
            if not os.path.exists(ckpt_name):
                # transparently handle the old file pattern for optim_states
                if "optim_states.pt" in ckpt_name:
                    ckpt_name_try = ckpt_name.replace("_optim_states.pt", "optim_states.pt")
                    if os.path.exists(ckpt_name_try):
                        zero_ckpt_names[i] = ckpt_name_try
                        continue

        return zero_ckpt_names

    def _get_mp_rank_zero_checkpoint_names(self, load_dir, tag, mp_rank, dp_world_size, bf16_mode):
        """
        Get ZeRO checkpoint names for a specific model parallel rank.

        Args:
            load_dir: Directory to load checkpoints from
            tag: Checkpoint tag
            mp_rank: Model parallel rank
            dp_world_size: Data parallel world size
            bf16_mode: Whether to look for bfloat16 checkpoints

        Returns:
            list: List of checkpoint file paths
        """
        zero_ckpt_names = []
        for dp_rank in range(dp_world_size):
            ckpt_name = self._get_rank_zero_ckpt_name(checkpoints_path=load_dir,
                                                      tag=tag,
                                                      mp_rank=mp_rank,
                                                      dp_rank=dp_rank,
                                                      bf16_mode=bf16_mode)
            zero_ckpt_names.append(ckpt_name)

        return zero_ckpt_names

    def _get_all_zero_checkpoint_state_dicts(self, zero_ckpt_names):
        """
        Load all ZeRO checkpoint state dicts.

        Args:
            zero_ckpt_names: List of checkpoint file paths

        Returns:
            list: List of optimizer state dicts
        """
        zero_sd_list = []
        for i, ckpt_name in enumerate(zero_ckpt_names):
            _state = None
            if ckpt_name is None:
                _state = {OPTIMIZER_STATE_DICT: None}
            # Fully load state for current rank
            elif self.engine.zero_elastic_checkpoint() or dist.get_rank(group=self.engine.optimizer.dp_process_group) == i:
                _state = self.engine.checkpoint_engine.load(
                    ckpt_name,
                    map_location='cpu',
                )
            else:
                _state = {OPTIMIZER_STATE_DICT: None}
            zero_sd_list.append(_state)

        zero_optimizer_sd = [sd[OPTIMIZER_STATE_DICT] for sd in zero_sd_list]
        logger.info(f"successfully read {len(zero_optimizer_sd)} ZeRO state_dicts for rank {self.engine.global_rank}")
        return zero_optimizer_sd

    # -------------------------------------------------------------------------
    # MoE checkpoint handling methods
    # -------------------------------------------------------------------------

    def _save_moe_checkpoint(self, save_dir, tag, client_state={}, exclude_frozen_parameters=False):
        """
        Save MoE (Mixture of Experts) checkpoint.

        Args:
            save_dir: Directory to save the checkpoint
            tag: Checkpoint tag
            client_state: Client state dictionary to include
            exclude_frozen_parameters: Whether to exclude frozen parameters
        """
        save_path = self._get_ckpt_name(save_dir, tag)

        # Using layer_#_export_# to save the model's expert state_dict
        moe_layer_id = 0
        for n_module, module in self.engine.module.named_modules():
            if isinstance(module, MoE):
                group_name = module.expert_group_name
                num_local_experts = module.num_local_experts
                expp_rank = groups._get_expert_parallel_rank(group_name)
                exp_dp_rank = groups._get_expert_data_parallel_rank(group_name)

                if not self.engine.checkpoint_engine.is_data_parallel_writer(exp_dp_rank):
                    moe_layer_id += 1
                    continue

                # get all moe parameters
                moe_state_dict = {}
                for n, p in module.state_dict().items():
                    if 'expert' in n and 'moe.gate.wg.weight' not in n:
                        moe_state_dict[n_module + '.' + n] = p
                moe_str_prefix = '.deepspeed_moe.experts.deepspeed_experts.'

                # Reorder the moe name rank, so that each checkpoint only has one expert
                experts_state_dict = defaultdict(dict)
                for key in list(moe_state_dict.keys()):
                    m = re.match(f".*{moe_str_prefix}([0-9]+).*", key)

                    local_expert_id = None
                    if not m:
                        logger.warning(f'No expert found in key {key}.')
                    else:
                        local_expert_id = m.group(1)

                    global_expert_id = expp_rank * num_local_experts + int(local_expert_id)
                    expert_key = key.replace(f'{moe_str_prefix}{local_expert_id}',
                                             f'{moe_str_prefix}{global_expert_id}')
                    # truncating extra tensor (shared) storage
                    truncated = moe_state_dict.pop(key).clone().detach()
                    experts_state_dict[str(global_expert_id)][expert_key] = truncated

                # save the moe parameters
                for global_expert_id, expert_state_dict in experts_state_dict.items():
                    moe_save_path = self._get_expert_ckpt_name(save_dir, moe_layer_id, global_expert_id, tag, self.engine.mpu)
                    if self.engine.random_ltd_enabled():
                        expert_state_dict = remove_random_ltd_state_dict(expert_state_dict)
                    saveable_state_dict = expert_state_dict
                    if self.engine.checkpoint_engine.preserves_storage_sharing():
                        saveable_state_dict = clone_tensors_for_torch_save(expert_state_dict)
                    self.engine.checkpoint_engine.save(saveable_state_dict, moe_save_path)
                moe_layer_id += 1

        self.engine._curr_ckpt_path = os.path.join(save_dir, tag)

        largest_group_name = groups._get_max_expert_size_name()
        expp_rank = groups._get_expert_parallel_rank(largest_group_name)
        exp_dp_rank = groups._get_expert_data_parallel_rank(largest_group_name)

        # In the case of E + D parallelism, only the
        # first expert parallel group should save the expert weights
        if not self.engine.checkpoint_engine.is_data_parallel_writer(exp_dp_rank):
            return

        # Save optimizer states. They are different across each exp parallel rank.
        optimizer_state = {
            'optimizer': self.engine.optimizer.state_dict() if self.engine.optimizer and not self.engine.zero_optimization() else None
        }
        file_path = self._get_optimizer_ckpt_name(save_dir, tag, expp_rank)
        saveable_state_dict = optimizer_state
        if self.engine.checkpoint_engine.preserves_storage_sharing():
            saveable_state_dict = clone_tensors_for_torch_save(optimizer_state)
        self.engine.checkpoint_engine.save(saveable_state_dict, file_path)

        # Load flow uses below saved file for model parameters, RNG and more
        if groups._get_data_parallel_rank() == 0:
            # Get non-moe parameters
            model_state_dict = self._get_non_moe_state_dict(
                self.module_state_dict(exclude_frozen_parameters=exclude_frozen_parameters))

            state = {
                'module': model_state_dict,
                'lr_scheduler': self.engine.lr_scheduler.state_dict() if self.engine.lr_scheduler is not None else None,
                'data_sampler': self.engine.training_dataloader.data_sampler.state_dict() if
                (self.engine.training_dataloader is not None and self.engine.curriculum_learning_enabled()) else None,
                'random_ltd': self.engine.random_ltd_scheduler.state_dict() if self.engine.random_ltd_enabled() else None,
                'sparse_tensor_module_names': self.engine.sparse_tensor_module_names,
                'skipped_steps': self.engine.skipped_steps,
                'global_steps': self.engine.global_steps,
                'global_samples': self.engine.global_samples,
                'dp_world_size': self.engine.dp_world_size,
                'mp_world_size': self.engine.mp_world_size,
                'num_experts': self.engine.num_experts
            }
            state.update(client_state)
            logger.info(f'Saving model checkpoint: {save_path}')
            saveable_state_dict = state
            if self.engine.checkpoint_engine.preserves_storage_sharing():
                saveable_state_dict = clone_tensors_for_torch_save(state)
            self.engine.checkpoint_engine.save(saveable_state_dict, save_path)

    def _load_moe_checkpoint(self, checkpoint_path, tag, state_dict, old_moe_load, model=None,
                             mpu=None, num_experts=1, checkpoint_engine=None):
        """
        Load MoE (Mixture of Experts) checkpoint.

        Args:
            checkpoint_path: Path to the checkpoint directory
            tag: Checkpoint tag
            state_dict: State dict to update with expert weights
            old_moe_load: Whether to use old MoE checkpoint format
            model: The model to load experts for
            mpu: Model parallel unit
            num_experts: Number of experts
            checkpoint_engine: Checkpoint engine to use
        """
        if checkpoint_engine is None:
            checkpoint_engine = TorchCheckpointEngine()

        if old_moe_load:
            expp_rank = groups._get_expert_data_parallel_rank(groups._get_max_expert_size_name())

            num_local_experts = max(num_experts) // groups._get_expert_parallel_world_size(
                groups._get_max_expert_size_name())
            for local_expert_id in range(num_local_experts):
                global_expert_id = expp_rank * num_local_experts + local_expert_id
                expert_state_dict = checkpoint_engine.load(
                    self._get_expert_ckpt_name(
                        checkpoint_path,
                        -1,  # -1 means ignore layer_id
                        global_expert_id,
                        tag,
                        mpu),
                    map_location=torch.device('cpu'))

                # Updating global -> local expert ids
                moe_str_prefix = '.deepspeed_moe.experts.deepspeed_experts.'
                for key in list(expert_state_dict.keys()):
                    local_key = key.replace(f'{moe_str_prefix}{global_expert_id}',
                                            f'{moe_str_prefix}{local_expert_id}')
                    expert_state_dict[local_key] = expert_state_dict.pop(key)
                state_dict.update(expert_state_dict)

        else:
            moe_layer_id = 0
            for n_module, module in model.named_modules():
                if isinstance(module, MoE):
                    group_name = module.expert_group_name
                    num_local_experts = module.num_local_experts
                    expp_rank = groups._get_expert_parallel_rank(group_name)
                    # loop all local_experts
                    for local_expert_id in range(num_local_experts):
                        global_expert_id = expp_rank * num_local_experts + local_expert_id
                        expert_state_dict = checkpoint_engine.load(
                            self._get_expert_ckpt_name(checkpoint_path, moe_layer_id, global_expert_id, tag, mpu),
                            map_location=torch.device('cpu'))
                        # Updating global -> local expert ids
                        moe_str_prefix = '.deepspeed_moe.experts.deepspeed_experts.'
                        for key in list(expert_state_dict.keys()):
                            local_key = key.replace(f'{moe_str_prefix}{global_expert_id}',
                                                    f'{moe_str_prefix}{local_expert_id}')
                            expert_state_dict[local_key] = expert_state_dict.pop(key)
                        state_dict.update(expert_state_dict)
                    moe_layer_id += 1

    @staticmethod
    def load_moe_state_dict(checkpoint_path, tag, state_dict, old_moe_load, model=None,
                            mpu=None, num_experts=1, checkpoint_engine=None):
        """
        Static method to load MoE state dict (for backwards compatibility).

        Args:
            checkpoint_path: Path to the checkpoint directory
            tag: Checkpoint tag
            state_dict: State dict to update with expert weights
            old_moe_load: Whether to use old MoE checkpoint format
            model: The model to load experts for
            mpu: Model parallel unit
            num_experts: Number of experts
            checkpoint_engine: Checkpoint engine to use
        """
        if checkpoint_engine is None:
            checkpoint_engine = TorchCheckpointEngine()

        if old_moe_load:
            expp_rank = groups._get_expert_data_parallel_rank(groups._get_max_expert_size_name())

            num_local_experts = max(num_experts) // groups._get_expert_parallel_world_size(
                groups._get_max_expert_size_name())
            for local_expert_id in range(num_local_experts):
                global_expert_id = expp_rank * num_local_experts + local_expert_id
                expert_state_dict = checkpoint_engine.load(
                    CheckpointManager._get_expert_ckpt_name(
                        checkpoint_path,
                        -1,  # -1 means ignore layer_id
                        global_expert_id,
                        tag,
                        mpu),
                    map_location=torch.device('cpu'))

                # Updating global -> local expert ids
                moe_str_prefix = '.deepspeed_moe.experts.deepspeed_experts.'
                for key in list(expert_state_dict.keys()):
                    local_key = key.replace(f'{moe_str_prefix}{global_expert_id}',
                                            f'{moe_str_prefix}{local_expert_id}')
                    expert_state_dict[local_key] = expert_state_dict.pop(key)
                state_dict.update(expert_state_dict)

        else:
            moe_layer_id = 0
            for n_module, module in model.named_modules():
                if isinstance(module, MoE):
                    group_name = module.expert_group_name
                    num_local_experts = module.num_local_experts
                    expp_rank = groups._get_expert_parallel_rank(group_name)
                    # loop all local_experts
                    for local_expert_id in range(num_local_experts):
                        global_expert_id = expp_rank * num_local_experts + local_expert_id
                        expert_state_dict = checkpoint_engine.load(
                            CheckpointManager._get_expert_ckpt_name(checkpoint_path, moe_layer_id,
                                                                    global_expert_id, tag, mpu),
                            map_location=torch.device('cpu'))
                        # Updating global -> local expert ids
                        moe_str_prefix = '.deepspeed_moe.experts.deepspeed_experts.'
                        for key in list(expert_state_dict.keys()):
                            local_key = key.replace(f'{moe_str_prefix}{global_expert_id}',
                                                    f'{moe_str_prefix}{local_expert_id}')
                            expert_state_dict[local_key] = expert_state_dict.pop(key)
                        state_dict.update(expert_state_dict)
                    moe_layer_id += 1

    def _get_non_moe_state_dict(self, full_state_dict):
        """
        Get the state dict of the non-MoE layers.

        Args:
            full_state_dict: Full model state dict

        Returns:
            dict: State dict with MoE expert weights removed
        """
        for key in list(full_state_dict.keys()):
            if 'expert' in key and 'moe.gate.wg.weight' not in key:
                full_state_dict.pop(key)

        return full_state_dict

    # -------------------------------------------------------------------------
    # State dict operations
    # -------------------------------------------------------------------------

    def module_state_dict(self, destination=None, prefix="", keep_vars=False, exclude_frozen_parameters=False):
        """
        Get the module state dict with optional frozen parameter exclusion.

        Args:
            destination: Optional destination dict
            prefix: Key prefix for state dict entries
            keep_vars: Whether to keep Variables instead of Tensor data
            exclude_frozen_parameters: Whether to exclude frozen parameters

        Returns:
            dict: Module state dictionary
        """
        sd = self.engine.module.state_dict(destination=destination, prefix=prefix, keep_vars=keep_vars)

        # Remove frozen parameter weights from state_dict if specified
        if exclude_frozen_parameters:
            for n, p in self.engine.module.named_parameters():
                if not p.requires_grad and n in sd:
                    del sd[n]

        if self.engine.random_ltd_enabled():
            sd = remove_random_ltd_state_dict(sd)
        return sd

    def _get_zero_param_shapes(self):
        """
        Get the shapes of ZeRO optimizer parameters.

        Returns a dict of name to shape mapping, only for the flattened fp32 weights saved by the
        optimizer. The names are exactly as in state_dict. The order is absolutely important, since
        the saved data is just flattened data with no identifiers and requires reconstruction in the
        same order it was saved.

        Returns:
            list: List of OrderedDicts mapping parameter names to shapes for each param group
        """
        param_group_shapes = []
        cnt = 0
        numel = 0

        # zero2 started using a round_robin_bit16_groups which is a shuffled version of bit16_groups -
        # if we don't use it, we get parameters ordered incorrectly
        if hasattr(self.engine.optimizer, "round_robin_bit16_groups"):
            bit16_groups = self.engine.optimizer.round_robin_bit16_groups
        elif self.engine.bfloat16_enabled() and hasattr(self.engine.optimizer, "bf16_groups"):
            bit16_groups = self.engine.optimizer.bf16_groups
        else:
            bit16_groups = self.engine.optimizer.bit16_groups if self.engine.zero_optimization_stage(
            ) == 2 else self.engine.optimizer.fp16_groups

        for bit16_group in bit16_groups:
            param_shapes = OrderedDict()
            for param in bit16_group:
                cnt += 1
                numel += param.ds_numel if hasattr(param, "ds_numel") else param.numel()
                shape = param.ds_shape if hasattr(param, "ds_shape") else param.shape
                if param not in self.engine.param_names:
                    raise ValueError("failed to find optimizer param in named params")
                name = self.engine.param_names[param]
                param_shapes[name] = shape

            param_group_shapes.append(param_shapes)

        return param_group_shapes

    def _get_buffer_names(self):
        """
        Get names of all persistent buffers in the module.

        Returns:
            list: List of buffer names with full path
        """
        buffer_names = []

        # we save buffer names so that we could extract later the real buffers from the saved
        # state_dict["module"] in the non-zero checkpoint - the buffers are already there but they
        # are intermixed with param placeholders

        # have to traverse the tree to be able to skip non-persistent buffers
        def get_layer_named_buffers(module, prefix=""):
            for name, buf in module.named_buffers(recurse=False):
                if buf is not None and name not in module._non_persistent_buffers_set:
                    buffer_names.append(prefix + name)

            for name, child in module.named_children():
                if child is not None:
                    get_layer_named_buffers(child, prefix + name + ".")

        get_layer_named_buffers(self.engine.module, prefix="")

        return buffer_names

    def _get_shared_params(self):
        """
        Get shared parameters information for checkpoint reconstruction.

        Returns a dict of shared params, which can later be used to reconstruct the original state dict,
        e.g. in `zero_to_fp32`. Each dict entry is a pair of param names, where the key is the name
        of the variable that isn't stored and the value is the actual param holding data.

        Returns:
            dict: Dictionary mapping shared parameter names to their source parameter names
        """
        shared_index = {}
        shared_params_by_full_name = {}

        is_zero3_model = (self.engine.zero_optimization_partition_weights()
                          and any(hasattr(param, "ds_id") for param in self.engine.module.parameters()))

        def get_layer_state_dict(module, prefix=""):
            # handle params
            for name, param in module.named_parameters(recurse=False):
                if param is None or (is_zero3_model and not hasattr(param, "ds_id")):
                    continue
                key = prefix + name

                # When weights are managed by stage 3, we can't rely on param.data_ptr() as it will be reused
                # as weights get gathered and reduced, but param.ds_id is unique across all zero weights
                # (and shared params will have the same param.ds_id)
                param_id = param.ds_id if is_zero3_model else param.data_ptr()

                if param_id in shared_index:
                    # shared weights
                    shared_params_by_full_name[key] = shared_index[param_id]
                else:
                    shared_index[param_id] = key

            for name, child in module.named_children():
                if child is not None:
                    get_layer_state_dict(child, prefix + name + ".")

        if dist.get_rank() == 0:
            get_layer_state_dict(self.engine.module, prefix="")

        return shared_params_by_full_name

    def _get_param_shape_func(self, param):
        """
        Get the shape of a parameter, handling ZeRO partitioned parameters.

        Args:
            param: Parameter to get shape for

        Returns:
            torch.Size: Parameter shape
        """
        return param.ds_shape if hasattr(param, 'ds_id') else param.shape

    def _get_param_fragment_func(self, param):
        """
        Get the fragment of a parameter on this rank.

        Args:
            param: Parameter to get fragment for

        Returns:
            torch.Tensor: Parameter fragment on CPU
        """
        return param.ds_tensor.detach().cpu() if hasattr(param, 'ds_id') else param.detach().cpu()

    def _get_zero_frozen_param_attributes(self, attr_func):
        """
        Get attributes of frozen parameters for ZeRO checkpointing.

        Args:
            attr_func: Function to extract attribute from parameter

        Returns:
            OrderedDict: Mapping of parameter names to their attributes
        """
        frozen_param_fragments = OrderedDict()

        for param in self.engine.module.parameters():
            if param.requires_grad:
                continue
            if param not in self.engine.param_names:
                raise ValueError(f"failed to find frozen {param} in named params")
            name = self.engine.param_names[param]
            frozen_param_fragments[name] = attr_func(param)

        return frozen_param_fragments

    # -------------------------------------------------------------------------
    # Tag validation
    # -------------------------------------------------------------------------

    def _checkpoint_tag_validation(self, tag):
        """
        Validate that checkpoint tag is consistent across all ranks.

        Args:
            tag: Checkpoint tag to validate
        """
        if self.engine.checkpoint_tag_validation_enabled():
            s_hash = hashlib.sha1(tag.encode())
            bhash = torch.ByteTensor([s_hash.digest()]).flatten().to(self.engine.device)
            max_bhash = bhash.clone()
            min_bhash = bhash.clone()
            dist.all_reduce(max_bhash, op=dist.ReduceOp.MAX)
            dist.all_reduce(min_bhash, op=dist.ReduceOp.MIN)
            valid = all(min_bhash == bhash) and all(max_bhash == bhash)
            msg = (f"[rank={dist.get_rank()}] The checkpoint tag name '{tag}' is not consistent across "
                   "all ranks. Including rank unique information in checkpoint tag could cause issues when "
                   "restoring with different world sizes.")
            if self.engine.checkpoint_tag_validation_fail():
                assert valid, msg
            elif not valid:
                logger.warning(msg)

    # -------------------------------------------------------------------------
    # Private helper methods
    # -------------------------------------------------------------------------

    def _optimizer_has_ckpt_event_prologue(self):
        """
        Check if optimizer has checkpoint event prologue.

        Returns:
            bool: True if optimizer has checkpoint_event_prologue method
        """
        return self.engine.optimizer is not None and hasattr(self.engine.optimizer, 'checkpoint_event_prologue')

    def _optimizer_has_ckpt_event_epilogue(self):
        """
        Check if optimizer has checkpoint event epilogue.

        Returns:
            bool: True if optimizer has checkpoint_event_epilogue method
        """
        return self.engine.optimizer is not None and hasattr(self.engine.optimizer, 'checkpoint_event_epilogue')

    def _create_checkpoint_file(self, save_dir, tag, zero_checkpoint):
        """
        Create checkpoint file and directory.

        Args:
            save_dir: Directory to save checkpoint
            tag: Checkpoint tag
            zero_checkpoint: Whether this is a ZeRO checkpoint

        Returns:
            bool: True if successful
        """
        name_function = (self._get_zero_ckpt_name if zero_checkpoint else self._get_ckpt_name)
        try:
            checkpoint_name = name_function(save_dir, tag)
            path = os.path.dirname(checkpoint_name)
            self.engine.checkpoint_engine.makedirs(path, exist_ok=True)
        except:
            logger.error(f"Failed saving model checkpoint to {save_dir} with tag {tag}")
            return False

        return True

    def _create_zero_checkpoint_files(self, save_dir, tag):
        """
        Create ZeRO checkpoint files for all ranks.

        Args:
            save_dir: Directory to save checkpoint
            tag: Checkpoint tag

        Returns:
            bool: True if successful
        """
        success = True
        # zero checkpoint files are created sequentially
        for rank in range(dist.get_world_size(self.engine.optimizer.dp_process_group)):
            if rank == self.engine.global_rank:
                success = self._create_checkpoint_file(save_dir, tag, True)

        return success

    def _save_checkpoint(self, save_dir, tag, client_state={}, exclude_frozen_parameters=False):
        """
        Save model checkpoint (non-MoE path).

        Args:
            save_dir: Directory to save checkpoint
            tag: Checkpoint tag
            client_state: Client state dictionary
            exclude_frozen_parameters: Whether to exclude frozen parameters
        """
        save_path = self._get_ckpt_name(save_dir, tag)

        zero_optimizer_state = self.engine.zero_optimization() or self.engine.bfloat16_enabled()

        save_frozen_param = self.engine.zero_optimization_partition_gradients() and not exclude_frozen_parameters

        # A hack to save the checkpointing directory. Pipeline parallelism overrides
        # module_state_dict() and uses this path to save the model. module_state_dict()
        # then instead just returns None. The module_state_dict() implementation in
        # PipelineEngine expects the save path to be set in self._curr_ckpt_path.
        self.engine._curr_ckpt_path = os.path.join(save_dir, tag)
        module = self.module_state_dict(exclude_frozen_parameters=exclude_frozen_parameters)
        self.engine._curr_ckpt_path = None

        state = dict(
            module=module,
            buffer_names=self._get_buffer_names(),
            optimizer=self.engine.optimizer.state_dict() if self.engine.optimizer and not zero_optimizer_state else None,
            param_shapes=self._get_zero_param_shapes() if self.engine.optimizer and zero_optimizer_state else None,
            frozen_param_shapes=self._get_zero_frozen_param_attributes(self._get_param_shape_func)
            if save_frozen_param else None,
            shared_params=self._get_shared_params() if self.engine.optimizer and zero_optimizer_state else None,
            frozen_param_fragments=self._get_zero_frozen_param_attributes(self._get_param_fragment_func)
            if save_frozen_param else None,
            lr_scheduler=self.engine.lr_scheduler.state_dict() if self.engine.lr_scheduler is not None else None,
            data_sampler=self.engine.training_dataloader.data_sampler.state_dict() if
            (self.engine.training_dataloader is not None and self.engine.curriculum_learning_enabled()) else None,
            random_ltd=self.engine.random_ltd_scheduler.state_dict() if self.engine.random_ltd_enabled() else None,
            sparse_tensor_module_names=self.engine.sparse_tensor_module_names,
            skipped_steps=self.engine.skipped_steps,
            global_steps=self.engine.global_steps,
            global_samples=self.engine.global_samples,
            dp_world_size=self.engine.seq_dp_world_size,
            mp_world_size=self.engine.mp_world_size,
            ds_config=self.engine.config,
            ds_version=version
        )
        state.update(client_state)
        log_dist(message=f'Saving model checkpoint: {save_path}', ranks=[0])

        if self.engine.save_non_zero_checkpoint:
            self.engine.checkpoint_engine.save(state_dict=state, path=save_path)

    def _load_checkpoint(self,
                         load_dir,
                         tag,
                         load_module_strict=True,
                         load_optimizer_states=True,
                         load_lr_scheduler_states=True,
                         load_module_only=False,
                         custom_load_fn=None):
        """
        Internal checkpoint loading implementation.

        Args:
            load_dir: Directory to load checkpoint from
            tag: Checkpoint tag
            load_module_strict: Whether to strictly enforce key matching
            load_optimizer_states: Whether to load optimizer states
            load_lr_scheduler_states: Whether to load LR scheduler states
            load_module_only: Whether to load only the model weights
            custom_load_fn: Custom model load function

        Returns:
            tuple: (load_path, client_state) or (None, None) if loading failed
        """
        from deepspeed.runtime.state_dict_factory import SDLoaderFactory
        from deepspeed.runtime.pipe.module import PipelineModule
        from deepspeed.checkpoint.zero_checkpoint import get_fp32_state_dict_from_zero_checkpoint

        ckpt_list = self._get_all_ckpt_names(load_dir, tag)
        sd_loader = SDLoaderFactory.get_sd_loader(ckpt_list, checkpoint_engine=self.engine.checkpoint_engine)

        is_pipe_parallel = isinstance(self.engine.module, PipelineModule)

        mp_rank = 0 if self.engine.mpu is None else self.engine.mpu.get_model_parallel_rank()
        load_path, checkpoint, _ = sd_loader.load(self.engine.mp_world_size, mp_rank, is_pipe_parallel=is_pipe_parallel)

        if checkpoint is None:
            return None, None

        fetch_z3_params = False
        if self.engine.zero_optimization_partition_weights() and not load_optimizer_states:
            checkpoint['module'] = get_fp32_state_dict_from_zero_checkpoint(load_dir)
            fetch_z3_params = True

        if is_pipe_parallel:
            # Pipeline parallelism uses this to load its own checkpoint files.
            self.engine._curr_ckpt_path = os.path.join(load_dir, tag)

        if self.engine.has_moe_layers:
            old_moe_load = False
            if not isinstance(checkpoint['num_experts'], list):
                old_moe_load = True
            self.load_moe_state_dict(load_dir,
                                     tag,
                                     state_dict=checkpoint['module'],
                                     old_moe_load=old_moe_load,
                                     model=self.engine.module,
                                     mpu=self.engine.mpu,
                                     num_experts=self.engine.num_experts,
                                     checkpoint_engine=self.engine.checkpoint_engine)

        if not self.engine.load_universal_checkpoint():
            self.engine.load_module_state_dict(checkpoint=checkpoint,
                                               strict=load_module_strict,
                                               custom_load_fn=custom_load_fn,
                                               fetch_z3_params=fetch_z3_params)

        self.engine.loaded_checkpoint_dp_world_size = checkpoint['dp_world_size']

        optim_checkpoint = None
        if load_module_only:
            deepspeed_states = ['module']
            if self.engine.optimizer is not None and hasattr(self.engine.optimizer, 'refresh_fp32_params'):
                self.engine.optimizer.refresh_fp32_params()
        else:
            has_zero_optimizer_state = self.engine.zero_optimization() or self.engine.bfloat16_enabled()
            if load_optimizer_states and self.engine.optimizer is not None and not has_zero_optimizer_state:
                if self.engine.has_moe_layers:
                    largest_group_name = groups._get_max_expert_size_name()
                    expp_rank = groups._get_expert_parallel_rank(largest_group_name)
                    optim_load_path = self._get_optimizer_ckpt_name(load_dir, tag, expp_rank)
                    optim_checkpoint = self.engine.checkpoint_engine.load(optim_load_path, map_location=torch.device('cpu'))
                else:
                    optim_checkpoint = checkpoint

                if self.engine.fp16_enabled() or self.engine.bfloat16_enabled():
                    self.engine.optimizer.load_state_dict(optim_checkpoint['optimizer'],
                                                         load_optimizer_states=load_optimizer_states)
                else:
                    optim_checkpoint = checkpoint

                self.engine.optimizer.load_state_dict(optim_checkpoint['optimizer'])

            if load_lr_scheduler_states and self.engine.lr_scheduler is not None:
                self.engine.lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])

            if self.engine.random_ltd_enabled() and self.engine.random_ltd_scheduler is not None and 'random_ltd' in checkpoint:
                self.engine.random_ltd_scheduler.load_state_dict(checkpoint['random_ltd'])

            if self.engine.training_dataloader is not None and self.engine.curriculum_learning_enabled(
            ) and 'data_sampler' in checkpoint:
                self.engine.training_dataloader.data_sampler.load_state_dict(checkpoint['data_sampler'])

            def get_sparse_tensor_module_names(original_set, loaded_set, original_parameters, loaded_parameters):
                result = set()

                for name in original_set:
                    if name in loaded_parameters and name not in loaded_set:
                        continue  # parameter existed in previous model and was not sparse
                    result.add(name)

                for name in loaded_set:
                    if name in original_parameters:
                        result.add(name)  # parameter exists in both configs and it was sparse

                return result

            if 'sparse_tensor_module_names' in checkpoint:
                sparse_tensor_module_names = checkpoint['sparse_tensor_module_names']
            elif 'csr_tensor_module_names' in checkpoint:
                sparse_tensor_module_names = checkpoint['csr_tensor_module_names']
            else:
                sparse_tensor_module_names = None
            if sparse_tensor_module_names is not None:
                if load_module_strict:
                    self.engine.sparse_tensor_module_names = sparse_tensor_module_names
                else:
                    self.engine.sparse_tensor_module_names = get_sparse_tensor_module_names(
                        self.engine.sparse_tensor_module_names, sparse_tensor_module_names,
                        dict(self.engine.module.named_parameters()), checkpoint["module"])

            self.engine.global_steps = checkpoint['global_steps']
            self.engine.global_samples = checkpoint.get('global_samples', self.engine.global_steps * self.engine.train_batch_size())
            self.engine.skipped_steps = checkpoint['skipped_steps']
            self.engine.loaded_checkpoint_mp_world_size = checkpoint['mp_world_size']
            deepspeed_states = [
                'module', 'sparse_tensor_module_names', 'skipped_steps', 'global_steps', 'dp_world_size',
                'mp_world_size', 'data_sampler', 'random_ltd'
            ]
        client_state = {}

        if load_lr_scheduler_states:
            deepspeed_states.append('lr_scheduler')
        if load_optimizer_states:
            deepspeed_states.append('optimizer')

        client_state = {key: value for key, value in checkpoint.items() if key not in deepspeed_states}

        if optim_checkpoint is not None:
            client_state['optimizer'] = optim_checkpoint['optimizer']

        return load_path, client_state

    def _copy_recovery_script(self, save_path):
        """
        Copy the zero_to_fp32.py recovery script to the checkpoint directory.

        Args:
            save_path: Path to save the script
        """
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        script = "zero_to_fp32.py"
        src = os.path.join(base_dir, "utils", script)
        dst = os.path.join(save_path, script)
        copyfile(src, dst)
        self._change_recovery_script_permissions(dst)

    def _change_recovery_script_permissions(self, dst):
        """
        Make the recovery script executable.

        Args:
            dst: Path to the script
        """
        # make executable (safeguard for file shares - Azure as example)
        try:
            os.chmod(dst, os.stat(dst).st_mode | stat.S_IEXEC)
        except (FileNotFoundError, PermissionError) as e:
            logger.info(
                f'Warning: Could not change permissions for {dst} due to error: {e}. Continuing without changing permissions.'
            )

    def _commit_decoupled_checkpoint(self):
        """
        Commit a decoupled checkpoint.
        """
        assert self.engine.checkpoint_engine.is_decoupled(), \
            f'{self.engine.checkpoint_engine} is not a Decoupled Checkpoint Engine'

        commit_info = self.engine.checkpoint_engine.get_commit_info()
        if commit_info is None:
            return

        self.engine.checkpoint_engine.commit(commit_info)

        if self.engine.global_rank == 0 and commit_info.save_latest:
            with open(os.path.join(commit_info.save_dir, 'latest'), 'w') as fd:
                fd.write(commit_info.tag)

        dist.barrier()
