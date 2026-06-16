"""Mamba-style selective state-space (S6) EEG temporal encoder.

Motivation: Transformers may be plateauing for long-ish biosignal sequences;
selective SSMs (Mamba) model temporal dynamics in linear time with
input-dependent state transitions, which suits EEG's continuous, non-stationary
dynamics. Here we test a Mamba-style temporal block as a drop-in replacement for
v1's single Transformer layer inside the EEG encoder.

Implementation note (honest labeling): this is a faithful pure-PyTorch
implementation of the Mamba S6 selective scan (input-dependent Δ, B, C; diagonal
A; discretized recurrence with a sequential scan). It is NOT the fused CUDA
``mamba-ssm`` kernel -- same math, simpler/slower scan -- so we call it a
"Mamba-style selective SSM", appropriate for T<=128 windowed EEG.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MambaBlock(nn.Module):
    """A single Mamba (S6) block: gated selective state-space over time.

    Input/return: (B, T, d_model). Linear-time in T via a sequential selective
    scan over the diagonal state (B, d_inner, d_state).
    """

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.d_model = d_model
        self.d_inner = expand * d_model
        self.d_state = d_state
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv,
                                groups=self.d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(self.d_inner, d_state * 2 + 1)  # -> B, C, and Δ rank-1
        self.dt_proj = nn.Linear(1, self.d_inner)
        # Diagonal state matrix A (negative real) parameterized in log space.
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        xz = self.in_proj(x)                       # (B, T, 2*d_inner)
        xin, z = xz.chunk(2, dim=-1)
        # causal depthwise conv over time
        xc = self.conv1d(xin.transpose(1, 2))[:, :, :t].transpose(1, 2)
        xc = F.silu(xc)                            # (B, T, d_inner)
        proj = self.x_proj(xc)                     # (B, T, 2*d_state + 1)
        B_t, C_t, dt = proj[..., : self.d_state], proj[..., self.d_state : 2 * self.d_state], proj[..., -1:]
        delta = F.softplus(self.dt_proj(dt))       # (B, T, d_inner) input-dependent step
        A = -torch.exp(self.A_log)                 # (d_inner, d_state)
        # discretize: dA=exp(Δ⊙A), dB=Δ⊙B
        dA = torch.exp(delta.unsqueeze(-1) * A)            # (B, T, d_inner, d_state)
        dB = delta.unsqueeze(-1) * B_t.unsqueeze(2)        # (B, T, d_inner, d_state)
        dBx = dB * xc.unsqueeze(-1)                         # (B, T, d_inner, d_state)
        h = x.new_zeros(b, self.d_inner, self.d_state)
        ys = []
        for i in range(t):                                 # selective scan (linear in T)
            h = dA[:, i] * h + dBx[:, i]
            ys.append((h * C_t[:, i].unsqueeze(1)).sum(-1))  # (B, d_inner)
        y = torch.stack(ys, dim=1)                          # (B, T, d_inner)
        y = y + xc * self.D
        y = y * F.silu(z)
        return self.out_proj(y)


class EEGEncoderMamba(nn.Module):
    """EEG encoder mirroring v1 but with a Mamba-style SSM temporal core.

    channel-attention -> depthwise temporal CNN -> MambaBlock(s) -> mean pool.
    Returns (embedding, channel_attention) to match :class:`cogalign.model.EEGEncoder`.
    """

    def __init__(self, n_channels: int = 128, embed_dim: int = 128, n_blocks: int = 2,
                 d_state: int = 16):
        super().__init__()
        self.channel_score = nn.Sequential(
            nn.Linear(n_channels, n_channels), nn.Tanh(), nn.Linear(n_channels, n_channels))
        self.temporal = nn.Sequential(
            nn.Conv1d(n_channels, n_channels, kernel_size=9, padding=4, groups=n_channels),
            nn.Conv1d(n_channels, 96, kernel_size=1), nn.BatchNorm1d(96), nn.GELU(),
            nn.Conv1d(96, 96, kernel_size=7, padding=3, groups=96),
            nn.Conv1d(96, 128, kernel_size=1), nn.BatchNorm1d(128), nn.GELU())
        self.blocks = nn.ModuleList(MambaBlock(128, d_state=d_state) for _ in range(n_blocks))
        self.norms = nn.ModuleList(nn.LayerNorm(128) for _ in range(n_blocks))
        self.out = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, embed_dim))

    def forward(self, eeg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        desc = eeg.abs().mean(dim=2)
        chan_attn = torch.softmax(self.channel_score(desc), dim=1)
        x = eeg * chan_attn.unsqueeze(-1)
        h = self.temporal(x).transpose(1, 2)               # (B, T, 128)
        for blk, norm in zip(self.blocks, self.norms):
            h = h + blk(norm(h))                            # residual Mamba blocks
        return self.out(h.mean(dim=1)), chan_attn
