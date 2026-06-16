"""Confound-aware residual module (CogAlign v2, module 5).

Goal: guarantee that the decoded surprisal signal comes from language
predictability and NOT from low-level confounds (row length ``n_char``, reading
duration ``dur``, serial ``position``, ``fixation_count``). Instead of only
checking partial correlation post-hoc, we bake it in as an inductive bias:

* :func:`orthogonality_penalty` — penalizes batch correlation between the neural
  embedding dimensions and the confound features (pushes the neural code to be
  linearly uncorrelated with confounds).
* :class:`ConfoundAdversary` — an optional gradient-reversal head that tries to
  predict the confounds from the neural embedding; reversing its gradient
  removes confound-linear-decodable information from the embedding.

LEAKAGE CONTRACT: confound features may ONLY enter this module. They are in the
forbidden-input list (config.FORBIDDEN_MODEL_COLUMNS incl. position/
fixation_count) and never reach the EEG/Eye encoder. Any standardization here is
fit on the training split only by the caller.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def orthogonality_penalty(z: torch.Tensor, confounds: torch.Tensor) -> torch.Tensor:
    """Mean squared Pearson correlation between embedding dims and confounds.

    ``z`` : (B, D) neural embedding. ``confounds`` : (B, K). Returns a scalar in
    [0, 1]; 0 iff every embedding dimension is (batch-)uncorrelated with every
    confound. Minimizing it decorrelates the neural code from the confounds.
    """
    if z.dim() != 2 or confounds.dim() != 2:
        raise ValueError("z and confounds must be 2-D (B, D) / (B, K)")
    if z.shape[0] != confounds.shape[0]:
        raise ValueError("batch size mismatch")
    if z.shape[0] < 2:
        return z.new_zeros(())
    zc = z - z.mean(0, keepdim=True)
    cc = confounds - confounds.mean(0, keepdim=True)
    zc = zc / (zc.std(0, keepdim=True) + 1e-5)
    cc = cc / (cc.std(0, keepdim=True) + 1e-5)
    n = z.shape[0]
    corr = (zc.t() @ cc) / n  # (D, K) Pearson correlations
    return corr.pow(2).mean()


class GradientReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lambd * g, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return GradientReverse.apply(x, lambd)


class ConfoundAdversary(nn.Module):
    """Gradient-reversal regressor that predicts confounds from the embedding.

    During training the MSE of predicting ``confounds`` from ``z`` is minimized
    w.r.t. the head's own weights, but the gradient into ``z`` is reversed, so
    the encoder is pushed to make confounds NON-linearly-decodable from ``z``.
    Use the returned loss as an auxiliary term (weighted by ``lambda_conf``).
    """

    def __init__(self, embed_dim: int, n_confounds: int, hidden: int = 64, lambd: float = 1.0):
        super().__init__()
        self.lambd = lambd
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden), nn.GELU(), nn.Linear(hidden, n_confounds)
        )

    def forward(self, z: torch.Tensor, confounds: torch.Tensor) -> torch.Tensor:
        pred = self.net(grad_reverse(z, self.lambd))
        return F.mse_loss(pred, confounds)
