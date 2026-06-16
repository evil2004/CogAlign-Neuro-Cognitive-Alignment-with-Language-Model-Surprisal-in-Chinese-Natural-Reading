"""Brain-region graph convolution over EEG electrodes (CogAlign v2, module 1b).

Reading engages a left-lateralized fronto-temporal language network; a graph
over electrodes (spatial adjacency / ROI connectivity) lets the encoder pool
information along that network rather than treating channels independently.

:func:`knn_adjacency` builds a symmetric k-NN adjacency from 3-D electrode
positions; :class:`RegionGraphConv` is a normalized-adjacency GCN layer
(GCN-style D^-1/2 (A+I) D^-1/2). Both are pure torch/numpy and unit-tested
without MNE (positions/adjacency are passed in).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def knn_adjacency(pos: np.ndarray, k: int = 8) -> np.ndarray:
    """Symmetric binary k-NN adjacency (no self-loops) from (C, 3) positions."""
    pos = np.asarray(pos, dtype=float)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError("pos must be (C, 3)")
    c = pos.shape[0]
    d2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    k = min(k, c - 1)
    nn_idx = np.argsort(d2, axis=1)[:, :k]
    A = np.zeros((c, c), dtype=np.float32)
    for i in range(c):
        A[i, nn_idx[i]] = 1.0
    A = np.maximum(A, A.T)  # symmetrize
    return A


def normalize_adjacency(A: np.ndarray) -> np.ndarray:
    """GCN normalization: D^-1/2 (A + I) D^-1/2."""
    A = np.asarray(A, dtype=np.float32)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be square (C, C)")
    A = A + np.eye(A.shape[0], dtype=np.float32)
    deg = A.sum(1)
    dinv = 1.0 / np.sqrt(np.clip(deg, 1e-8, None))
    return (dinv[:, None] * A) * dinv[None, :]


class RegionGraphConv(nn.Module):
    """Stacked normalized-adjacency graph-conv layers over channels.

    Input  : (B, C, F_in) per-channel features.
    Output : (B, C, F_out). The (fixed) normalized adjacency is registered as a
    buffer so it moves with the module and is not trained.
    """

    def __init__(self, adjacency: np.ndarray, in_dim: int, hidden: int = 64,
                 out_dim: int = 64, n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        A_norm = torch.tensor(normalize_adjacency(adjacency), dtype=torch.float32)
        self.register_buffer("A", A_norm)
        dims = [in_dim] + [hidden] * (n_layers - 1) + [out_dim]
        self.layers = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(n_layers))
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError("x must be (B, C, F)")
        if x.shape[1] != self.A.shape[0]:
            raise ValueError(f"channel count {x.shape[1]} != adjacency {self.A.shape[0]}")
        h = x
        for i, lin in enumerate(self.layers):
            h = torch.einsum("cd,bdf->bcf", self.A, h)  # neighborhood aggregation
            h = lin(h)
            if i < len(self.layers) - 1:
                h = self.drop(self.act(h))
        return h
