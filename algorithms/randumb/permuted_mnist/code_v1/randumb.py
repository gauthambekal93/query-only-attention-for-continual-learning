# -*- coding: utf-8 -*-
"""Online Kernel-NCM using fixed Random Fourier Features.

This is the ``-Decorrelate`` / Kernel-NCM ablation from the RanDumb paper:
fixed RBF random features -> cumulative class means -> cosine NCM.

There is no covariance, inverse, optimizer, gradient update, FIFO support set,
or task-boundary reset. ``RanDumb`` remains as an import-compatible alias.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RanDumb_KernelNCM(nn.Module):
    """Fixed RFF embedding with an online cumulative nearest-class-mean head."""

    def __init__(
        self,
        input_size,
        num_outputs=10,
        num_features=25000,
        gamma=1.0,
        ridge=None,
        seed=None,
        device=None,
        feature_chunk_size=4096,
        query_batch_size=256,
        eps=1e-12,
    ):
        super().__init__()

        if input_size <= 0 or num_outputs <= 0 or num_features <= 0:
            raise ValueError("input_size, num_outputs and num_features must be positive")
        if gamma <= 0:
            raise ValueError("gamma must be positive")
        if feature_chunk_size <= 0:
            raise ValueError("feature_chunk_size must be positive")
        if query_batch_size <= 0:
            raise ValueError("query_batch_size must be positive")

        self.input_size = int(input_size)
        self.num_outputs = int(num_outputs)
        self.num_features = int(num_features)
        self.gamma = float(gamma)
        self.seed = None if seed is None else int(seed)
        self.feature_chunk_size = int(feature_chunk_size)
        self.query_batch_size = int(query_batch_size)
        self.eps = float(eps)

        # Kept only so the old constructor call containing ridge=... works.
        # Kernel-NCM has no covariance and therefore does not use ridge.
        del ridge

        if device is None:
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(device)

        # sklearn RBFSampler-equivalent map:
        # W_ij ~ N(0, 2*gamma), b_j ~ Uniform(0, 2*pi),
        # phi(x) = sqrt(2/D) cos(xW + b).
        generator = None
        if self.seed is not None:
            generator = torch.Generator(device=device)
            generator.manual_seed(self.seed)

        self.register_buffer(
            "random_weights",
            torch.randn(
                self.input_size,
                self.num_features,
                generator=generator,
                dtype=torch.float32,
                device=device,
            ) * math.sqrt(2.0 * self.gamma),
        )
        self.register_buffer(
            "random_offset",
            torch.rand(
                self.num_features,
                generator=generator,
                dtype=torch.float32,
                device=device,
            ) * (2.0 * math.pi),
        )
        self.register_buffer(
            "class_counts",
            torch.zeros(self.num_outputs, dtype=torch.long, device=device),
        )
        self.register_buffer(
            "class_means",
            torch.zeros(
                self.num_outputs,
                self.num_features,
                dtype=torch.float32,
                device=device,
            ),
        )

    @property
    def device(self):
        return self.random_weights.device

    @torch.no_grad()
    def transform(self, x):
        """Transform [batch, input_size] into [batch, num_features] RFFs."""
        x = x.to(self.device, dtype=torch.float32)
        if x.ndim > 2:
            x = x.reshape(x.shape[0], -1)
        if x.ndim != 2 or x.shape[1] != self.input_size:
            raise ValueError(
                f"Expected input shape [batch, {self.input_size}], "
                f"received {tuple(x.shape)}"
            )

        # Chunk the output dimension to control temporary evaluation memory.
        scale = math.sqrt(2.0 / self.num_features)
        features = []
        for start in range(0, self.num_features, self.feature_chunk_size):
            end = min(start + self.feature_chunk_size, self.num_features)
            projection = (
                x @ self.random_weights[:, start:end]
                + self.random_offset[start:end]
            )
            features.append(torch.cos(projection).mul_(scale))
        return torch.cat(features, dim=1)

    @torch.no_grad()
    def inference(self, query_x):
        """Return cosine-similarity scores shaped [batch, num_outputs]."""
        if query_x.shape[0] == 0:
            return torch.empty(
                (0, self.num_outputs), dtype=torch.float32, device=self.device
            )
        seen_classes = torch.where(self.class_counts > 0)[0]
        if seen_classes.numel() == 0:
            # Before the first update all classes tie; argmax predicts class 0.
            return torch.zeros(
                (query_x.shape[0], self.num_outputs),
                dtype=torch.float32,
                device=self.device,
            )

        normalized_means = F.normalize(
            self.class_means[seen_classes], p=2, dim=1, eps=self.eps
        )

        # The existing runner passes the complete test set to prediction().
        # Process it in sample chunks so [num_test, 25000] is never allocated.
        score_chunks = []
        for start in range(0, query_x.shape[0], self.query_batch_size):
            end = min(start + self.query_batch_size, query_x.shape[0])
            query_features = self.transform(query_x[start:end])
            normalized_queries = F.normalize(
                query_features, p=2, dim=1, eps=self.eps
            )
            chunk_scores = torch.full(
                (end - start, self.num_outputs),
                float("-inf"),
                dtype=query_features.dtype,
                device=self.device,
            )
            chunk_scores[:, seen_classes] = normalized_queries @ normalized_means.T
            score_chunks.append(chunk_scores)
        return torch.cat(score_chunks, dim=0)

    @torch.no_grad()
    def prediction(self, data_manager_obj, query_x):
        """Compatibility with net.prediction(data_manager_obj, query_x)."""
        del data_manager_obj
        return self.inference(query_x)

    @torch.no_grad()
    def track_estimates(self, x, y):
        """Update cumulative class means after prequential prediction."""
        y = y.to(self.device, dtype=torch.long).reshape(-1)
        features = self.transform(x)
        if features.shape[0] != y.shape[0]:
            raise ValueError("x and y must contain the same number of samples")
        if y.numel() and (
            int(y.min().item()) < 0 or int(y.max().item()) >= self.num_outputs
        ):
            raise ValueError("label outside configured num_outputs range")

        for label_tensor in torch.unique(y):
            label = int(label_tensor.item())
            class_batch = features[y == label]
            batch_count = int(class_batch.shape[0])
            if batch_count == 0:
                continue

            old_count = int(self.class_counts[label].item())
            new_count = old_count + batch_count
            batch_mean = class_batch.mean(dim=0)

            # Exact cumulative mean, independent of batch grouping.
            self.class_means[label].add_(
                (batch_mean - self.class_means[label])
                * (batch_count / float(new_count))
            )
            self.class_counts[label] = new_count

    @torch.no_grad()
    def reset_estimates(self):
        """Clear class statistics while retaining the fixed RFF mapping."""
        self.class_counts.zero_()
        self.class_means.zero_()



