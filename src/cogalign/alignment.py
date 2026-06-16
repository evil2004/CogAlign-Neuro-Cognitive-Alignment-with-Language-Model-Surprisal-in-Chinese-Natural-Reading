"""Neuro-cognitive alignment module (CogAlign v2, module 3 -- the centerpiece).

The thesis of CogAlign v2 is that EEG during Chinese natural reading should be
aligned not to a static sentence embedding but to the language model's
*predictive-coding signature*: the joint structure of multi-layer hidden states,
surprisal and next-token entropy. This file provides the reusable alignment
primitives, each tied to a concrete cognitive claim:

* :class:`LayerAttention` -- learns which LM layer aligns with the brain
  (turning the post-hoc CKA-peak observation into an end-to-end mechanism;
  representational-hierarchy hypothesis).
* :class:`CrossModalAlignment` -- EEG time-window queries attend over LM token
  states (where/when neural responses track linguistic prediction).
* :func:`info_nce` / :func:`barlow_twins_loss` / :func:`soft_cca_loss` --
  contrastive + redundancy-reducing + canonical-correlation alignment of the two
  views (avoids representational collapse).
* :func:`predictive_coding_loss` -- ties an EEG-derived prediction-error
  magnitude to surprisal/entropy (prediction error == surprisal), the explicit
  neuro-cognitive link rather than generic sentence similarity.

All functions are batch-wise and differentiable. The losses are designed so that
zero loss corresponds to the intended aligned/decorrelated solution (asserted by
tests in tests/test_alignment.py).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def info_nce(a: torch.Tensor, b: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """Symmetric InfoNCE between paired rows of ``a`` and ``b`` (lower=aligned)."""
    a = F.normalize(a, dim=1)
    b = F.normalize(b, dim=1)
    logits = a @ b.t() / temperature
    labels = torch.arange(a.shape[0], device=a.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Linear CKA similarity in [0, 1] (1 = identical representation geometry)."""
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    xy = (x.t() @ y).pow(2).sum()
    xx = (x.t() @ x).pow(2).sum()
    yy = (y.t() @ y).pow(2).sum()
    return xy / (torch.sqrt(xx * yy) + 1e-8)


def barlow_twins_loss(a: torch.Tensor, b: torch.Tensor, lambda_off: float = 5e-3) -> torch.Tensor:
    """Barlow-Twins redundancy-reduction loss on the cross-correlation matrix.

    Pushes the batch-normalized cross-correlation of the two views to identity:
    diagonal -> 1 (invariance), off-diagonal -> 0 (decorrelation). Minimized when
    the two aligned views agree dimension-wise and carry non-redundant features.
    """
    n, d = a.shape
    a = (a - a.mean(0)) / (a.std(0) + 1e-5)
    b = (b - b.mean(0)) / (b.std(0) + 1e-5)
    c = (a.t() @ b) / n  # (d, d)
    on_diag = (torch.diagonal(c) - 1.0).pow(2).sum()
    off = c.pow(2).sum() - torch.diagonal(c).pow(2).sum()
    return on_diag + lambda_off * off


def soft_cca_loss(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """CCA-style alignment: negative mean canonical correlation (lower=aligned).

    Computes the trace-norm of the whitened cross-covariance (sum of canonical
    correlations) and returns its negative mean, so minimizing maximizes the
    shared linear subspace between EEG and LM views.
    """
    n, d = a.shape
    a = a - a.mean(0, keepdim=True)
    b = b - b.mean(0, keepdim=True)
    s_aa = (a.t() @ a) / (n - 1) + eps * torch.eye(d, device=a.device)
    s_bb = (b.t() @ b) / (n - 1) + eps * torch.eye(d, device=a.device)
    s_ab = (a.t() @ b) / (n - 1)
    inv_sqrt_aa = _inv_sqrt_psd(s_aa)
    inv_sqrt_bb = _inv_sqrt_psd(s_bb)
    t = inv_sqrt_aa @ s_ab @ inv_sqrt_bb
    sv = torch.linalg.svdvals(t)
    corr = sv.clamp(max=1.0).mean()
    return -corr


def _inv_sqrt_psd(m: torch.Tensor) -> torch.Tensor:
    evals, evecs = torch.linalg.eigh(m)
    evals = evals.clamp(min=1e-6)
    return evecs @ torch.diag(evals.rsqrt()) @ evecs.t()


def predictive_coding_loss(
    eeg_pe: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    corr_weight: float = 1.0,
) -> torch.Tensor:
    """Tie an EEG-derived prediction-error magnitude to surprisal/entropy.

    ``eeg_pe`` is a per-sample scalar produced by the EEG encoder (the magnitude
    of its prediction-error projection); ``target`` is the (standardized)
    surprisal or entropy. The loss = standardized MSE + ``corr_weight`` * (1 -
    Pearson correlation), so it rewards both calibration and rank agreement --
    the explicit "prediction error == surprisal" neuro-cognitive link.
    """
    eeg_pe = eeg_pe.reshape(-1)
    target = target.reshape(-1)
    if mask is not None:
        mask = mask.reshape(-1) > 0.5
        eeg_pe, target = eeg_pe[mask], target[mask]
    if eeg_pe.numel() < 2:
        return eeg_pe.new_zeros(())
    ez = (eeg_pe - eeg_pe.mean()) / (eeg_pe.std() + 1e-5)
    tz = (target - target.mean()) / (target.std() + 1e-5)
    mse = F.mse_loss(ez, tz)
    corr = (ez * tz).mean()  # Pearson r of standardized vars
    return mse + corr_weight * (1.0 - corr)


class LayerAttention(nn.Module):
    """ELMo-style learnable soft attention over LM layers.

    Given stacked per-token hidden states of shape (B, T, L, D) returns a
    layer-mixed (B, T, D) plus the normalized layer weights, so the model
    *discovers* which layer aligns with the neural signal.
    """

    def __init__(self, n_layers: int, scale: bool = True):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(n_layers))
        self.gamma = nn.Parameter(torch.ones(())) if scale else None

    def forward(self, layers: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if layers.dim() != 4:
            raise ValueError(f"expected (B, T, L, D); got {tuple(layers.shape)}")
        w = torch.softmax(self.weights, dim=0)  # (L,)
        mixed = torch.einsum("btld,l->btd", layers, w)
        if self.gamma is not None:
            mixed = self.gamma * mixed
        return mixed, w


class CrossModalAlignment(nn.Module):
    """EEG time-window queries cross-attend over LM token states.

    EEG side: a sequence of window embeddings (B, Tw, eeg_dim).
    LM side: a sequence of (layer-attended) token states (B, Tt, lm_dim).
    Both are projected to ``d``; EEG queries attend over LM keys/values. Returns
    a pooled aligned EEG embedding (B, d) and the attention weights (B, Tw, Tt)
    for interpretability (where/when the brain tracks the LM).
    """

    def __init__(self, eeg_dim: int, lm_dim: int, d: int = 128, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.q_proj = nn.Linear(eeg_dim, d)
        self.kv_proj = nn.Linear(lm_dim, d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d)

    def forward(
        self,
        eeg_seq: torch.Tensor,
        lm_seq: torch.Tensor,
        lm_key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = self.q_proj(eeg_seq)
        kv = self.kv_proj(lm_seq)
        attn_out, attn_w = self.attn(
            q, kv, kv, key_padding_mask=lm_key_padding_mask, need_weights=True, average_attn_weights=True
        )
        pooled = self.norm(attn_out.mean(dim=1))
        return pooled, attn_w
