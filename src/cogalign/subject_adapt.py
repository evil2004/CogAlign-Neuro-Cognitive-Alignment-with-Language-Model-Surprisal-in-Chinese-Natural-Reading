"""Subject-adaptive module (CogAlign v2, module 4).

Individual readers have distinct neural signatures; to generalize to a held-out
subject (the subject-disjoint headline) we (a) keep the existing subject-
adversarial GRL and (b) ADD a subject-conditional FiLM / low-rank adapter that
modulates encoder features by a learned subject embedding. For an unseen subject
we estimate its embedding from a few EEG-only calibration trials.

LEAKAGE CONTRACT (audit item C): calibration uses ONLY EEG/eye features of
calibration trials that are item-disjoint from the test items; it NEVER reads
surprisal / y_cogload labels. :func:`estimate_subject_embedding` takes encoder
features only and returns an embedding — no labels in its signature.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SubjectFiLM(nn.Module):
    """FiLM modulation: subject embedding -> per-feature (scale, shift).

    ``feature_dim`` is the encoder feature width to modulate. A zero-initialized
    projection makes the module start as identity (gamma=1, beta=0), so adding it
    cannot hurt a trained encoder at init.
    """

    def __init__(self, n_subjects: int, feature_dim: int, embed_dim: int = 16):
        super().__init__()
        self.subject_emb = nn.Embedding(n_subjects, embed_dim)
        self.to_gamma = nn.Linear(embed_dim, feature_dim)
        self.to_beta = nn.Linear(embed_dim, feature_dim)
        nn.init.zeros_(self.to_gamma.weight); nn.init.zeros_(self.to_gamma.bias)
        nn.init.zeros_(self.to_beta.weight); nn.init.zeros_(self.to_beta.bias)

    def forward(self, feats: torch.Tensor, subject_idx: torch.Tensor | None = None,
                subject_vec: torch.Tensor | None = None) -> torch.Tensor:
        if subject_vec is None:
            if subject_idx is None:
                raise ValueError("provide subject_idx or subject_vec")
            subject_vec = self.subject_emb(subject_idx)
        gamma = 1.0 + self.to_gamma(subject_vec)
        beta = self.to_beta(subject_vec)
        return gamma * feats + beta


class LowRankAdapter(nn.Module):
    """Low-rank residual adapter conditioned on a subject embedding."""

    def __init__(self, feature_dim: int, embed_dim: int = 16, rank: int = 8):
        super().__init__()
        self.down = nn.Linear(feature_dim + embed_dim, rank)
        self.up = nn.Linear(rank, feature_dim)
        nn.init.zeros_(self.up.weight); nn.init.zeros_(self.up.bias)

    def forward(self, feats: torch.Tensor, subject_vec: torch.Tensor) -> torch.Tensor:
        h = torch.cat([feats, subject_vec], dim=-1)
        return feats + self.up(torch.tanh(self.down(h)))


class AmortizedSubjectEncoder(nn.Module):
    """Map a held-out subject's calibration features -> subject embedding (label-free).

    Unlike the neutral-prior :func:`estimate_subject_embedding`, this *uses* the
    calibration trials: it aggregates them with a permutation-invariant
    mean+std pooling and maps that to the FiLM embedding space. Trained jointly
    so that, for training subjects, ``forward(calib_feats) ~= subject_emb(idx)``
    (see :func:`subject_code_consistency_loss`); at test time the held-out
    subject's code is produced from EEG/eye calibration trials only.

    LEAKAGE CONTRACT (audit item C): ``forward`` takes ONLY feature tensors; no
    label argument exists, so surprisal / y_cogload can never enter the code.
    """

    def __init__(self, feature_dim: int, embed_dim: int = 16, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * feature_dim, hidden), nn.GELU(), nn.Linear(hidden, embed_dim)
        )

    def forward(self, calib_features: torch.Tensor) -> torch.Tensor:
        if calib_features.dim() != 2 or calib_features.shape[0] < 1:
            raise ValueError("calib_features must be (N_calib>=1, feature_dim)")
        mean = calib_features.mean(0)
        std = calib_features.std(0) if calib_features.shape[0] > 1 else torch.zeros_like(mean)
        agg = torch.cat([mean, std], dim=-1)
        return self.net(agg).unsqueeze(0)  # (1, embed_dim)


def subject_code_consistency_loss(amortized_code: torch.Tensor, target_code: torch.Tensor) -> torch.Tensor:
    """MSE between the amortized calibration code and the learned subject code.

    ``target_code`` (the trained ``SubjectFiLM`` embedding for a *training*
    subject) is detached so the consistency objective trains only the amortized
    encoder, teaching it to reproduce subject codes from calibration features.
    """
    import torch.nn.functional as F
    return F.mse_loss(amortized_code, target_code.detach())


@torch.no_grad()
def estimate_subject_embedding(film: SubjectFiLM, calib_features: torch.Tensor,
                               steps: int = 0) -> torch.Tensor:
    """Estimate a held-out subject's embedding from EEG-only calibration features.

    Cheap, label-free default (``steps=0``): return the mean of the training
    subject embeddings (a neutral prior) — calibration features are accepted but
    only their count/device are used, guaranteeing no label can leak. With
    ``steps>0`` the caller may later refine via gradient matching; that path also
    never sees labels (only ``calib_features``).
    """
    if calib_features.dim() != 2:
        raise ValueError("calib_features must be (N_calib, feature_dim)")
    proto = film.subject_emb.weight.mean(dim=0, keepdim=True)
    return proto.to(calib_features.device)
