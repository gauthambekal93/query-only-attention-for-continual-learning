# -*- coding: utf-8 -*-
"""
Created on Sat Mar 21 19:28:16 2026

@author: gauthambekal93
"""
import math
import numpy as np
import torch
import torch.nn.functional as F


def hash_to_unit_float(task_id: int, key: int) -> float:
    """Deterministically map task_id and key to a value in [0, 1]."""

    x = math.sin(
        (task_id + 1) * (key + 1) * 12.9898
    ) * 43758.5453

    return x - math.floor(x)


def hash_to_int(
    task_id: int,
    key: int,
    low: int,
    high: int
) -> int:
    """Deterministically map task_id and key to an integer."""

    u = hash_to_unit_float(task_id, key)

    return int(low + u * (high - low))


def get_task_params(task_id: int):
    """Generate the ordinary augmentation parameters for one task."""

    return {
        "crop": hash_to_int(task_id, 0, 2, 9),

        "noise": hash_to_unit_float(task_id, 1) * 0.1,

        "blur": hash_to_int(task_id, 2, 0, 5),

        "brightness": hash_to_unit_float(task_id, 3) * 0.3,

        "contrast": hash_to_unit_float(task_id, 4) * 0.3,

        "cutout": hash_to_int(task_id, 5, 0, 12),

        "color_shift": hash_to_unit_float(task_id, 6) * 0.3,

        "desaturate": hash_to_unit_float(task_id, 7),
    }


def augment_batch(
    x: torch.Tensor,
    params: dict
) -> torch.Tensor:
    """
    Apply the original stochastic augmentations.

    The augmentation strengths are task-specific, but individual
    random values are sampled separately for every image.
    """

    B, C, H, W = x.shape
    device = x.device

    x = x.clone()

    # --------------------------------------------------
    # 1. Random horizontal flip
    # --------------------------------------------------
    flip_mask = torch.rand(B, device=device) < 0.5

    x[flip_mask] = torch.flip(
        x[flip_mask],
        dims=[3]
    )

    # --------------------------------------------------
    # 2. Random crop
    # --------------------------------------------------
    crop_pad = params["crop"]

    if crop_pad > 0:
        x = F.pad(
            x,
            (crop_pad, crop_pad, crop_pad, crop_pad),
            mode="reflect"
        )

        off_y = torch.randint(
            low=0,
            high=2 * crop_pad + 1,
            size=(B,),
            device=device
        )

        off_x = torch.randint(
            low=0,
            high=2 * crop_pad + 1,
            size=(B,),
            device=device
        )

        y_grid = torch.arange(
            H,
            device=device
        ).view(1, H, 1)

        x_grid = torch.arange(
            W,
            device=device
        ).view(1, 1, W)

        y_idx = y_grid + off_y.view(B, 1, 1)
        x_idx = x_grid + off_x.view(B, 1, 1)

        y_idx = y_idx.unsqueeze(1).expand(
            -1,
            C,
            -1,
            W
        )

        x_idx = x_idx.unsqueeze(1).expand(
            -1,
            C,
            H,
            -1
        )

        b_idx = torch.arange(
            B,
            device=device
        ).view(B, 1, 1, 1).expand(
            -1,
            C,
            H,
            W
        )

        c_idx = torch.arange(
            C,
            device=device
        ).view(1, C, 1, 1).expand(
            B,
            -1,
            H,
            W
        )

        x = x[
            b_idx,
            c_idx,
            y_idx,
            x_idx
        ]

    # --------------------------------------------------
    # 3. Random Gaussian noise
    # --------------------------------------------------
    if params["noise"] > 0:
        x = x + torch.randn_like(x) * params["noise"]

    # --------------------------------------------------
    # 4. Blur
    # --------------------------------------------------
    if params["blur"] > 0:
        kernel_size = params["blur"] * 2 + 1
        blur_pad = kernel_size // 2

        x = F.avg_pool2d(
            F.pad(
                x,
                (blur_pad, blur_pad, blur_pad, blur_pad),
                mode="reflect"
            ),
            kernel_size=kernel_size,
            stride=1
        )

    # --------------------------------------------------
    # 5. Random brightness and contrast
    # --------------------------------------------------
    if (
        params["brightness"] > 0
        or params["contrast"] > 0
    ):
        image_mean = x.mean(
            dim=(2, 3),
            keepdim=True
        )

        brightness = (
            1.0
            + (
                torch.rand(
                    B,
                    1,
                    1,
                    1,
                    device=device
                ) * 2
                - 1
            ) * params["brightness"]
        )

        contrast = (
            1.0
            + (
                torch.rand(
                    B,
                    1,
                    1,
                    1,
                    device=device
                ) * 2
                - 1
            ) * params["contrast"]
        )

        x = (x - image_mean) * contrast + image_mean
        x = x * brightness

    # --------------------------------------------------
    # 6. Random color shift
    # --------------------------------------------------
    if params["color_shift"] > 0:
        channel_scale = (
            1.0
            + (
                torch.rand(
                    B,
                    C,
                    1,
                    1,
                    device=device
                ) * 2
                - 1
            ) * params["color_shift"]
        )

        x = x * channel_scale

    # --------------------------------------------------
    # 7. Desaturation
    # --------------------------------------------------
    if params["desaturate"] > 0:
        gray = x.mean(
            dim=1,
            keepdim=True
        )

        gray = gray.repeat(
            1,
            C,
            1,
            1
        )

        alpha = params["desaturate"]

        x = alpha * gray + (1 - alpha) * x

    # --------------------------------------------------
    # 8. Random cutout
    # --------------------------------------------------
    if params["cutout"] > 0:
        hole_size = params["cutout"]

        cy = torch.randint(
            low=0,
            high=H,
            size=(B,),
            device=device
        )

        cx = torch.randint(
            low=0,
            high=W,
            size=(B,),
            device=device
        )

        half = hole_size // 2

        y_coordinates = torch.arange(
            H,
            device=device
        ).view(1, H, 1).expand(
            B,
            -1,
            W
        )

        x_coordinates = torch.arange(
            W,
            device=device
        ).view(1, 1, W).expand(
            B,
            H,
            -1
        )

        cy = cy.view(B, 1, 1)
        cx = cx.view(B, 1, 1)

        mask = (
            (y_coordinates >= cy - half)
            & (y_coordinates <= cy + half)
            & (x_coordinates >= cx - half)
            & (x_coordinates <= cx + half)
        )

        x = x.masked_fill(
            mask.unsqueeze(1),
            0.0
        )

    return torch.clamp(
        x,
        min=-3.0,
        max=3.0
    )


def get_patch_permutation(
    task_id: int,
    number_of_patches: int,
    device: torch.device
) -> torch.Tensor:
    """
    Generate one deterministic patch permutation for a task.

    The same task_id always produces the same permutation.
    """

    random_generator = np.random.default_rng(
        seed=10_000 + task_id
    )

    permutation = random_generator.permutation(
        number_of_patches
    )

    return torch.as_tensor(
        permutation,
        dtype=torch.long,
        device=device
    )


def permute_patches(
    x: torch.Tensor,
    task_id: int,
    patch_size: int = 4
) -> torch.Tensor:
    """
    Apply the same fixed patch permutation to every image in a task.

    Parameters
    ----------
    x:
        Image batch with shape [B, C, H, W].

    task_id:
        Determines the patch permutation. The same task_id gives the
        same permutation for training and test images.

    patch_size:
        Width and height of each square patch.

        For 32x32 images:
            patch_size=8 gives 16 patches.
            patch_size=4 gives 64 patches.
            patch_size=2 gives 256 patches.
    """

    if x.ndim != 4:
        raise ValueError(
            "Expected x to have shape [B, C, H, W]"
        )

    B, C, H, W = x.shape

    if H % patch_size != 0:
        raise ValueError(
            f"Image height {H} is not divisible by "
            f"patch_size={patch_size}"
        )

    if W % patch_size != 0:
        raise ValueError(
            f"Image width {W} is not divisible by "
            f"patch_size={patch_size}"
        )

    grid_height = H // patch_size
    grid_width = W // patch_size

    number_of_patches = grid_height * grid_width

    permutation = get_patch_permutation(
        task_id=task_id,
        number_of_patches=number_of_patches,
        device=x.device
    )

    # Initially:
    # [B, C, H, W]
    #
    # After reshape:
    # [B, C, grid_height, patch_size,
    #        grid_width, patch_size]
    patches = x.reshape(
        B,
        C,
        grid_height,
        patch_size,
        grid_width,
        patch_size
    )

    # Move patch-grid dimensions together:
    #
    # [B, grid_height, grid_width,
    #     C, patch_size, patch_size]
    patches = patches.permute(
        0,
        2,
        4,
        1,
        3,
        5
    )

    # Put all patches into one dimension:
    #
    # [B, number_of_patches, C,
    #     patch_size, patch_size]
    patches = patches.reshape(
        B,
        number_of_patches,
        C,
        patch_size,
        patch_size
    )

    # The same permutation is applied across all B images.
    patches = patches[:, permutation]

    # Recreate the patch grid.
    patches = patches.reshape(
        B,
        grid_height,
        grid_width,
        C,
        patch_size,
        patch_size
    )

    # Move channels back to dimension 1.
    patches = patches.permute(
        0,
        3,
        1,
        4,
        2,
        5
    )

    # Reconstruct the images.
    x = patches.reshape(
        B,
        C,
        H,
        W
    )

    return x