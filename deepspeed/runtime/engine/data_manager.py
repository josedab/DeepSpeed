# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

"""
Data Manager module for DeepSpeed engine modularization.
Handles DataLoader related functionality including data sampling and curriculum learning.
"""

import torch
from deepspeed.runtime.dataloader import DeepSpeedDataLoader
from deepspeed.runtime.constants import ROUTE_TRAIN, ROUTE_PREDICT, ROUTE_EVAL
from deepspeed.runtime.data_pipeline.constants import (
    DATA_SAMPLING, DATA_ROUTING, DATA_SAMPLING_ENABLED, CURRICULUM_LEARNING,
    CURRICULUM_LEARNING_ENABLED, DATA_SAMPLING_NUM_WORKERS, RANDOM_LTD,
    RANDOM_LTD_ENABLED, DATA_EFFICIENCY, DATA_PARALLEL_GROUP, GLOBAL_RANK,
    GRADIENT_ACCUMULATION_STEPS
)


class DataManager:
    """
    Manages DataLoader creation and data sampling for DeepSpeed engine.

    This class handles:
    - Creating DeepSpeed DataLoaders with proper configuration
    - Managing distributed samplers
    - Supporting curriculum learning configuration
    """

    def __init__(self, engine):
        """
        Initialize the DataManager with a reference to the engine.

        Args:
            engine: The DeepSpeed engine instance that owns this data manager
        """
        self.engine = engine

    @staticmethod
    def is_map_style_dataset(obj):
        """
        Check if the object is a map-style dataset.

        Args:
            obj: Object to check

        Returns:
            bool: True if the object has __getitem__ and __len__ methods
        """
        return hasattr(obj, "__getitem__") and hasattr(obj, "__len__")

    @staticmethod
    def is_iterable_style_dataset(obj):
        """
        Check if the object is an iterable-style dataset.

        Args:
            obj: Object to check

        Returns:
            bool: True if the object is an instance of IterableDataset
        """
        return isinstance(obj, torch.utils.data.IterableDataset)

    def deepspeed_io(self,
                     dataset,
                     batch_size=None,
                     route=ROUTE_TRAIN,
                     pin_memory=True,
                     data_sampler=None,
                     collate_fn=None,
                     num_local_io_workers=None):
        """
        Create a DeepSpeed DataLoader with proper configuration.

        This method creates a DeepSpeedDataLoader that handles distributed sampling,
        curriculum learning, and other DeepSpeed-specific data loading features.

        Args:
            dataset: PyTorch Dataset (map-style or iterable-style)
            batch_size: Batch size per GPU. If None, uses engine's train_micro_batch_size_per_gpu
            route: Data route type (ROUTE_TRAIN, ROUTE_EVAL, or ROUTE_PREDICT)
            pin_memory: Whether to pin memory for faster GPU transfer
            data_sampler: Custom data sampler. If None, creates appropriate sampler based on route
            collate_fn: Custom collate function. If None, uses engine's collate_fn
            num_local_io_workers: Number of data loading workers

        Returns:
            DeepSpeedDataLoader: Configured dataloader for the dataset

        Raises:
            ValueError: If dataset is not a valid PyTorch Dataset
        """
        if not (self.is_map_style_dataset(dataset) or self.is_iterable_style_dataset(dataset)):
            raise ValueError("Training data must be a torch Dataset")

        if batch_size is None:
            batch_size = self.engine.train_micro_batch_size_per_gpu()

        if collate_fn is None:
            collate_fn = self.engine.collate_fn

        # Currently we only use timer in train route
        deepspeed_io_timer = None
        if route == ROUTE_TRAIN:
            deepspeed_io_timer = self.engine.tput_timer

        # If mpu is provided, forward world size and parallel rank to sampler.
        data_parallel_world_size = self.engine.dp_world_size
        data_parallel_rank = self.engine.global_rank
        if self.engine.mpu is not None:
            data_parallel_world_size = self.engine.mpu.get_data_parallel_world_size()
            data_parallel_rank = self.engine.mpu.get_data_parallel_rank()

        if data_sampler is None and (route == ROUTE_PREDICT or route == ROUTE_EVAL):
            data_sampler = torch.utils.data.DistributedSampler(
                dataset,
                num_replicas=data_parallel_world_size,
                rank=data_parallel_rank,
                shuffle=False,
            )

        deepspeed_dataloader_config = {}
        if self.engine.curriculum_learning_enabled():
            deepspeed_dataloader_config = {
                CURRICULUM_LEARNING: self.engine.curriculum_learning_enabled(),
                DATA_EFFICIENCY: self.engine.data_efficiency_config(),
                DATA_PARALLEL_GROUP: self.engine.data_parallel_group,
                GRADIENT_ACCUMULATION_STEPS: self.engine.gradient_accumulation_steps(),
                GLOBAL_RANK: self.engine.global_rank,
                DATA_SAMPLING_NUM_WORKERS: self.engine.data_sampling_config()[DATA_SAMPLING_NUM_WORKERS]
            }

        return DeepSpeedDataLoader(
            dataset=dataset,
            batch_size=batch_size,
            pin_memory=pin_memory,
            collate_fn=collate_fn,
            local_rank=self.engine.local_rank,
            tput_timer=deepspeed_io_timer,
            num_local_io_workers=num_local_io_workers,
            data_sampler=data_sampler,
            data_parallel_world_size=data_parallel_world_size,
            data_parallel_rank=data_parallel_rank,
            dataloader_drop_last=self.engine.dataloader_drop_last(),
            deepspeed_dataloader_config=deepspeed_dataloader_config
        )

    def data_efficiency_config(self):
        """
        Get the data efficiency configuration from the engine.

        Returns:
            dict: Data efficiency configuration
        """
        return self.engine.data_efficiency_config()

    def data_sampling_enabled(self):
        """
        Check if data sampling is enabled.

        Returns:
            bool: True if data sampling is enabled
        """
        return self.engine._config.data_efficiency_config[DATA_SAMPLING][DATA_SAMPLING_ENABLED]

    def data_sampling_config(self):
        """
        Get the data sampling configuration from the engine.

        Returns:
            dict: Data sampling configuration
        """
        return self.engine.data_sampling_config()

    def curriculum_learning_enabled(self):
        """
        Check if curriculum learning is enabled.

        Returns:
            bool: True if curriculum learning is enabled
        """
        return self.engine.curriculum_learning_enabled()

    def curriculum_learning_config(self):
        """
        Get the curriculum learning configuration from the engine.

        Returns:
            dict: Curriculum learning configuration
        """
        return self.engine._config.data_efficiency_config[DATA_SAMPLING][CURRICULUM_LEARNING]

    def random_ltd_enabled(self):
        """
        Check if random LTD (Layer Token Dropping) is enabled.

        Returns:
            bool: True if random LTD is enabled
        """
        return self.engine._config.data_efficiency_config[DATA_ROUTING][RANDOM_LTD][RANDOM_LTD_ENABLED]

    def random_ltd_config(self):
        """
        Get the random LTD configuration from the engine.

        Returns:
            dict: Random LTD configuration
        """
        return self.engine._config.data_efficiency_config[DATA_ROUTING][RANDOM_LTD]

    def dataloader_drop_last(self):
        """
        Check if dataloader should drop the last incomplete batch.

        Returns:
            bool: True if last incomplete batch should be dropped
        """
        return self.engine.dataloader_drop_last()
