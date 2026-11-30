# -*- coding: utf-8 -*-
"""
Created on Fri Dec 19 11:09:43 2025

@author: gauthambekal93
"""



import os

import torch
import torch.nn.functional as F
from torchvision import datasets, transforms

from augmentations import (
    get_task_params,
    augment_batch,
    permute_patches
)


class DataManager:

    def __init__(
        self,
        device,
        root,
        data_dir,
        classes_per_task,
        total_classes,
        num_old_task_window,
        num_datapoints_per_timestep,
        num_tasks,
        fifo_buffer_size,
        fifo_samples_per_label,
        patch_size=4,
        transformation_type="patch_permutation"
    ):

        self.device = device

        self.data_path = os.path.join(
            root,
            data_dir
        )

        self.classes_per_task = classes_per_task
        self.total_classes = total_classes

        self.num_old_task_window = num_old_task_window
        self.num_tasks = num_tasks

        self.current_task_id = 0

        self.train_x = []
        self.train_y = []

        self.test_x = []
        self.test_y = []

        self.task_train_x = {}
        self.task_train_y = {}

        self.task_test_x = {}
        self.task_test_y = {}

        self.fifo_x = torch.zeros(
            fifo_buffer_size,
            3,
            32,
            32,
            device=self.device
        )

        self.fifo_y = torch.zeros(
            fifo_buffer_size,
            dtype=torch.long,
            device=self.device
        )

        self.fifo_samples_per_label = fifo_samples_per_label
        self.fifo_counter = 0

        self.num_datapoints_per_timestep = (
            num_datapoints_per_timestep
        )

        # Available choices:
        #
        # "patch_permutation"
        # "original_augmentation"
        # "augmentation_and_patch_permutation"
        # "none"
        self.transformation_type = transformation_type

        self.patch_size = patch_size

    def create_cifar_data(self):

        transform = transforms.Compose([
            transforms.ToTensor(),

            transforms.Normalize(
                mean=(
                    0.5071,
                    0.4867,
                    0.4408
                ),
                std=(
                    0.2675,
                    0.2565,
                    0.2761
                )
            )
        ])

        self.train_set = datasets.CIFAR100(
            root=self.data_path,
            train=True,
            download=False,
            transform=transform
        )

        self.test_set = datasets.CIFAR100(
            root=self.data_path,
            train=False,
            download=False,
            transform=transform
        )

        for image, label in self.train_set:
            self.train_x.append(image)
            self.train_y.append(label)

        self.train_x = torch.stack(
            self.train_x
        ).to(self.device)

        self.train_y = torch.tensor(
            self.train_y,
            dtype=torch.long,
            device=self.device
        )

        for image, label in self.test_set:
            self.test_x.append(image)
            self.test_y.append(label)

        self.test_x = torch.stack(
            self.test_x
        ).to(self.device)

        self.test_y = torch.tensor(
            self.test_y,
            dtype=torch.long,
            device=self.device
        )

    def relable_data(
        self,
        labels,
        task_labels
    ):

        new_labels = torch.empty_like(labels)

        for new_label, old_label in enumerate(task_labels):
            new_labels[labels == old_label] = new_label

        return new_labels

    def transform_task_images(
        self,
        images,
        task_id
    ):
        """
        Apply the selected task transformation.

        Train and test images receive the same patch permutation
        whenever they use the same task_id.
        """

        if self.transformation_type == "patch_permutation":

            images = permute_patches(
                images,
                task_id=task_id,
                patch_size=self.patch_size
            )

        elif self.transformation_type == "original_augmentation":

            params = get_task_params(task_id)

            images = augment_batch(
                images,
                params
            )

        elif (
            self.transformation_type
            == "augmentation_and_patch_permutation"
        ):

            params = get_task_params(task_id)

            images = augment_batch(
                images,
                params
            )

            images = permute_patches(
                images,
                task_id=task_id,
                patch_size=self.patch_size
            )

        elif self.transformation_type == "none":

            images = images.clone()

        else:
            raise ValueError(
                "Unknown transformation_type: "
                f"{self.transformation_type}"
            )

        return images

    def create_task_data(self):

        # Randomly select the original CIFAR-100 classes
        # belonging to this task.
        task_labels = torch.randperm(
            self.total_classes,
            device=self.device
        )[:self.classes_per_task]

        # ==================================================
        # Training data
        # ==================================================
        train_mask = torch.isin(
            self.train_y,
            task_labels
        )

        train_x = self.train_x[train_mask]
        train_y = self.train_y[train_mask]

        # Apply the task transformation before shuffling.
        train_x = self.transform_task_images(
            images=train_x,
            task_id=self.current_task_id
        )

        data_permutation = torch.randperm(
            train_x.shape[0],
            device=self.device
        )

        train_x = train_x[data_permutation]
        train_y = train_y[data_permutation]

        train_y = self.relable_data(
            labels=train_y,
            task_labels=task_labels
        )

        self.task_train_x[
            self.current_task_id
        ] = train_x

        self.task_train_y[
            self.current_task_id
        ] = train_y

        # ==================================================
        # Test data
        # ==================================================
        test_mask = torch.isin(
            self.test_y,
            task_labels
        )

        test_x = self.test_x[test_mask]
        test_y = self.test_y[test_mask]

        # Because current_task_id is identical, test images
        # get exactly the same patch permutation as training
        # images from this task.
        test_x = self.transform_task_images(
            images=test_x,
            task_id=self.current_task_id
        )

        test_y = self.relable_data(
            labels=test_y,
            task_labels=task_labels
        )

        self.task_test_x[
            self.current_task_id
        ] = test_x

        self.task_test_y[
            self.current_task_id
        ] = test_y

    def fill_fifo_buffer(
        self,
        x,
        y
    ):
        """
        Insert samples into the circular FIFO buffer.

        This implementation correctly handles insertion that crosses
        the end of the buffer.
        """

        buffer_size = len(self.fifo_x)
        batch_size = x.shape[0]

        start_index = self.fifo_counter % buffer_size
        end_index = start_index + batch_size

        if end_index <= buffer_size:

            self.fifo_x[
                start_index:end_index
            ] = x.clone()

            self.fifo_y[
                start_index:end_index
            ] = y.clone()

        else:
            first_part_size = buffer_size - start_index
            second_part_size = batch_size - first_part_size

            self.fifo_x[
                start_index:
            ] = x[:first_part_size].clone()

            self.fifo_y[
                start_index:
            ] = y[:first_part_size].clone()

            self.fifo_x[
                :second_part_size
            ] = x[first_part_size:].clone()

            self.fifo_y[
                :second_part_size
            ] = y[first_part_size:].clone()

        self.fifo_counter += batch_size

    def get_fifo_data(self):

        support_x = self.fifo_x.clone()
        support_y = self.fifo_y.clone()

        selected_support_x = []
        selected_support_y = []

        unique_labels = torch.arange(
            self.classes_per_task,
            device=self.device
        )

        for label in unique_labels:

            matched_ids = (
                support_y == label
            ).nonzero(
                as_tuple=True
            )[0]

            number_of_samples = min(
                self.fifo_samples_per_label,
                matched_ids.size(0)
            )

            if number_of_samples == 0:
                continue

            random_order = torch.randperm(
                matched_ids.size(0),
                device=matched_ids.device
            )

            selected_ids = matched_ids[
                random_order[:number_of_samples]
            ]

            selected_support_x.append(
                support_x[selected_ids]
            )

            selected_support_y.append(
                support_y[selected_ids]
            )

        if len(selected_support_x) == 0:
            raise RuntimeError(
                "No valid samples were found in the FIFO buffer."
            )

        selected_support_x = torch.cat(
            selected_support_x,
            dim=0
        )

        selected_support_y = torch.cat(
            selected_support_y,
            dim=0
        )

        selected_support_y = F.one_hot(
            selected_support_y,
            num_classes=self.classes_per_task
        ).to(self.device)

        return (
            selected_support_x,
            selected_support_y
        )

    def delete_data(self):

        task_to_delete = (
            self.current_task_id
            - self.num_old_task_window
        )

        del self.task_train_x[task_to_delete]
        del self.task_train_y[task_to_delete]

        del self.task_test_x[task_to_delete]
        del self.task_test_y[task_to_delete]