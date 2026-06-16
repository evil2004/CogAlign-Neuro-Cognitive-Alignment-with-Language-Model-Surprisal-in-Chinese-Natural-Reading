"""CogAlignV2 — the self-research model assembling the five v2 modules.

Pipeline (all sub-blocks are individually unit-tested in their own modules):

  EEG (module 1)   : TFR per-channel/window features -> RegionGraphConv over the
                     electrode graph -> channel-attention pool per window ->
                     a window-level EEG sequence + a pooled EEG embedding.
  LM  (module 2)   : precomputed multi-layer hidden states (B, L, D) ->
                     LayerAttention (learned layer mixing) for a single LM vector,
                     AND the raw layer stack as the LM "sequence".
  Align (module 3) : InfoNCE / Barlow align the pure-EEG representation with the
                     LM vector; a predictive-coding head ties an EEG
                     prediction-error scalar to surprisal/entropy.

LEAK-FREE PREDICTION (critical)
-------------------------------
``surprisal`` is computed FROM the LM, so feeding LM hidden states into the
surprisal-prediction head would let the model read the target off its own input
(circular leakage). Therefore the prediction path (``shift_pred``) uses EEG/eye
ONLY -- the LM features are a TRAINING-TIME alignment *target* and are never an
inference input. ``CrossModalAlignment`` (EEG-query over LM) is intentionally NOT
in the prediction/loss path here: its attended output is LM-valued, so it cannot
feed prediction without leaking; it is reserved for the future token-level
external variant / interpretability where LM is the held target only.
  Subject (mod. 4) : SubjectFiLM modulation of the shared embedding (identity at
                     init); held-out subjects use an amortized calibration code.
  Confound (mod.5) : confounds enter ONLY confound_loss (GRL adversary +
                     orthogonality); never the EEG/LM/eye encoders.

The model takes PRE-COMPUTED, leak-free, text-derived LM features and TFR tensors
(built in the data pipeline), so the forward pass holds no LM and reads no labels.
``compute_losses`` returns the weighted training objective; a runner owns the
two-stage / early-stopping schedule (train-only standardization, val selection).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .alignment import (
    LayerAttention, barlow_twins_loss, info_nce, predictive_coding_loss,
)
from .confound import ConfoundAdversary, orthogonality_penalty
from .graph import RegionGraphConv, normalize_adjacency
from .model import EEGEncoder, EyeEncoder
from .subject_adapt import SubjectFiLM


class EEGEncoderV2(nn.Module):
    """TFR -> region-graph -> channel-attention pooling -> EEG window sequence.

    Input  : tfr (B, C, Tw, Bd) per-channel/window/band features (leak-free,
             computed without ``dur``; see :mod:`cogalign.tfr`).
    Output : window_seq (B, Tw, embed_dim) and pooled (B, embed_dim).
    """

    def __init__(self, adjacency: np.ndarray, n_bands: int, embed_dim: int = 128,
                 graph_hidden: int = 64):
        super().__init__()
        self.graph = RegionGraphConv(adjacency, in_dim=n_bands, hidden=graph_hidden,
                                     out_dim=graph_hidden, n_layers=2)
        self.chan_score = nn.Sequential(nn.Linear(graph_hidden, graph_hidden), nn.Tanh(),
                                        nn.Linear(graph_hidden, 1))
        self.proj = nn.Sequential(nn.LayerNorm(graph_hidden), nn.Linear(graph_hidden, embed_dim))

    def forward(self, tfr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if tfr.dim() != 4:
            raise ValueError("tfr must be (B, C, Tw, Bd)")
        b, c, tw, bd = tfr.shape
        x = tfr.permute(0, 2, 1, 3).reshape(b * tw, c, bd)  # (B*Tw, C, Bd)
        h = self.graph(x)                                   # (B*Tw, C, H)
        attn = torch.softmax(self.chan_score(h), dim=1)     # (B*Tw, C, 1)
        pooled_ch = (h * attn).sum(dim=1)                   # (B*Tw, H)
        seq = self.proj(pooled_ch).reshape(b, tw, -1)       # (B, Tw, embed_dim)
        pooled = seq.mean(dim=1)                            # (B, embed_dim)
        return seq, pooled


class CogAlignV2(nn.Module):
    def __init__(
        self,
        adjacency: np.ndarray,
        n_bands: int,
        n_eye_features: int,
        n_subjects: int,
        lm_dim: int = 768,
        n_lm_layers: int = 13,
        embed_dim: int = 128,
        n_confounds: int = 0,
        use_subject_film: bool = True,
        use_confound: bool = True,
        use_eye: bool = True,
        subject_grl_lambda: float = 0.2,
        confound_grl_lambda: float = 1.0,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.use_subject_film = use_subject_film
        self.use_confound = use_confound
        self.use_eye = use_eye
        self.eeg_encoder = EEGEncoderV2(adjacency, n_bands, embed_dim=embed_dim)
        self.eye_encoder = EyeEncoder(n_eye_features, embed_dim=embed_dim)
        # LM side (alignment target ONLY -- never an input to prediction)
        self.layer_attention = LayerAttention(n_lm_layers)
        self.lm_proj = nn.Sequential(nn.LayerNorm(lm_dim), nn.Linear(lm_dim, embed_dim))
        self.eeg_align = nn.Linear(embed_dim, embed_dim)  # EEG-side projection for alignment
        # fusion of EEG-pooled and eye ONLY (LM-free prediction path)
        self.fuse = nn.Sequential(nn.Linear(embed_dim * 2, embed_dim), nn.GELU(),
                                  nn.LayerNorm(embed_dim))
        # heads
        self.shift_head = nn.Linear(embed_dim, 1)         # surprisal regression
        self.pe_head = nn.Linear(embed_dim, 1)            # EEG prediction-error scalar
        if use_subject_film:
            self.subject_film = SubjectFiLM(n_subjects, feature_dim=embed_dim)
        self.subject_head = nn.Sequential(nn.Linear(embed_dim, 64), nn.GELU(),
                                          nn.Linear(64, n_subjects))
        if use_confound:
            if n_confounds <= 0:
                raise ValueError("use_confound=True requires n_confounds > 0")
            self.confound_adversary = ConfoundAdversary(embed_dim, n_confounds, lambd=confound_grl_lambda)
        self.subject_grl_lambda = subject_grl_lambda

    def forward(self, tfr, eye, lm_layer_feats=None, subject_idx=None, subject_vec=None):
        """Predict from EEG/eye ONLY. ``lm_layer_feats`` (the alignment target) is
        optional and used only to expose the LM vector for the training-time
        alignment loss; it never affects ``shift_pred`` (no target leakage)."""
        eeg_seq, eeg_pooled = self.eeg_encoder(tfr)
        if self.use_subject_film and (subject_idx is not None or subject_vec is not None):
            eeg_pooled = self.subject_film(eeg_pooled, subject_idx=subject_idx, subject_vec=subject_vec)
        eye_z, _ = self.eye_encoder(eye)
        if not self.use_eye:
            eye_z = torch.zeros_like(eye_z)
        fused = self.fuse(torch.cat([eeg_pooled, eye_z], dim=1))  # LM-free prediction path
        out = {
            "eeg_pooled": eeg_pooled, "eye_z": eye_z, "fused": fused,
            "eeg_align": self.eeg_align(eeg_pooled),       # EEG-side alignment representation
            "shift_pred": self.shift_head(fused).squeeze(-1),
            "pe_scalar": self.pe_head(eeg_pooled).squeeze(-1),
            "layer_weights": self.layer_attention.weights.detach(),
        }
        if lm_layer_feats is not None:
            # LM alignment TARGET only (training); not part of the prediction graph.
            lm_vec = self.layer_attention(lm_layer_feats.unsqueeze(1))[0].squeeze(1)
            out["lm_vec"] = self.lm_proj(lm_vec)
        return out

    def compute_losses(
        self, out, target, valid_mask=None, confounds=None,
        w_reg=1.0, w_align=0.3, w_pc=0.3, w_barlow=0.1, w_confound=0.2,
    ) -> dict[str, torch.Tensor]:
        """Weighted CogAlign v2 objective. ``target`` = standardized surprisal.

        All terms are leak-free: confounds feed only the confound penalty; the
        regression/predictive-coding targets are labels used for loss only.
        """
        pred = out["shift_pred"].reshape(-1)
        tgt = target.reshape(-1)
        if valid_mask is not None:
            m = valid_mask.reshape(-1) > 0.5
        else:
            m = torch.ones_like(tgt, dtype=torch.bool)
        reg = F.mse_loss(pred[m], tgt[m]) if m.any() else pred.new_zeros(())
        # Alignment uses the pure-EEG representation vs the LM target vector.
        if "lm_vec" in out:
            align = info_nce(out["eeg_align"], out["lm_vec"])
            barlow = barlow_twins_loss(out["eeg_align"], out["lm_vec"])
        else:
            align = out["fused"].new_zeros(())
            barlow = out["fused"].new_zeros(())
        pc = predictive_coding_loss(out["pe_scalar"], tgt, mask=m.float())
        conf = out["fused"].new_zeros(())
        if self.use_confound and confounds is not None:
            conf = self.confound_adversary(out["fused"], confounds) + \
                orthogonality_penalty(out["fused"], confounds)
        total = w_reg * reg + w_align * align + w_pc * pc + w_barlow * barlow + w_confound * conf
        return {"total": total, "reg": reg, "align": align, "pc": pc,
                "barlow": barlow, "confound": conf}


class CogAlignV2b(nn.Module):
    """CogAlign v2b — v1's proven raw-temporal EEG encoder + v2 alignment add-ons.

    Motivated by the honest finding that the TFR+graph-only EEGEncoderV2
    underperformed v1's raw-temporal encoder on dual-heldout. v2b keeps the
    encoder that works (EEGEncoder: channel-attn -> temporal CNN -> transformer)
    and ADDS the v2 training-time objectives -- LM multi-layer alignment
    (InfoNCE/Barlow), predictive coding, subject-FiLM, confound -- to test
    whether aligning EEG to the LM predictive-coding signature improves surprisal
    decoding on a strong encoder.

    Leak-free: surprisal is predicted from EEG (and optional eye) ONLY; LM
    features are a training-time alignment target, never an inference input
    (same contract as :class:`CogAlignV2`).
    """

    def __init__(
        self,
        n_eye_features: int,
        n_subjects: int,
        n_channels: int = 128,
        lm_dim: int = 768,
        n_lm_layers: int = 13,
        embed_dim: int = 128,
        n_confounds: int = 0,
        use_subject_film: bool = True,
        use_confound: bool = True,
        use_eye: bool = False,
        confound_grl_lambda: float = 1.0,
        encoder_kind: str = "raw",
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.use_subject_film = use_subject_film
        self.use_confound = use_confound
        self.use_eye = use_eye
        self.encoder_kind = encoder_kind
        if encoder_kind == "mamba":
            from .ssm import EEGEncoderMamba
            self.eeg_encoder = EEGEncoderMamba(n_channels=n_channels, embed_dim=embed_dim)
        else:
            self.eeg_encoder = EEGEncoder(n_channels=n_channels, embed_dim=embed_dim)
        self.eye_encoder = EyeEncoder(n_eye_features, embed_dim=embed_dim)
        self.layer_attention = LayerAttention(n_lm_layers)
        self.lm_proj = nn.Sequential(nn.LayerNorm(lm_dim), nn.Linear(lm_dim, embed_dim))
        self.eeg_align = nn.Linear(embed_dim, embed_dim)
        if use_eye:
            self.fuse = nn.Sequential(nn.Linear(embed_dim * 2, embed_dim), nn.GELU(),
                                      nn.LayerNorm(embed_dim))
        self.shift_head = nn.Linear(embed_dim, 1)
        self.pe_head = nn.Linear(embed_dim, 1)
        if use_subject_film:
            self.subject_film = SubjectFiLM(n_subjects, feature_dim=embed_dim)
        if use_confound:
            if n_confounds <= 0:
                raise ValueError("use_confound=True requires n_confounds > 0")
            self.confound_adversary = ConfoundAdversary(embed_dim, n_confounds, lambd=confound_grl_lambda)

    def forward(self, eeg, eye, lm_layer_feats=None, subject_idx=None, subject_vec=None):
        eeg_z, _ = self.eeg_encoder(eeg)  # raw-temporal encoder (v1)
        if self.use_subject_film and (subject_idx is not None or subject_vec is not None):
            eeg_z = self.subject_film(eeg_z, subject_idx=subject_idx, subject_vec=subject_vec)
        if self.use_eye:
            eye_z, _ = self.eye_encoder(eye)
            fused = self.fuse(torch.cat([eeg_z, eye_z], dim=1))
        else:
            eye_z = torch.zeros_like(eeg_z)
            fused = eeg_z
        out = {
            "eeg_pooled": eeg_z, "eye_z": eye_z, "fused": fused,
            "eeg_align": self.eeg_align(eeg_z),
            "shift_pred": self.shift_head(fused).squeeze(-1),
            "pe_scalar": self.pe_head(eeg_z).squeeze(-1),
            "layer_weights": self.layer_attention.weights.detach(),
        }
        if lm_layer_feats is not None:
            lm_vec = self.layer_attention(lm_layer_feats.unsqueeze(1))[0].squeeze(1)
            out["lm_vec"] = self.lm_proj(lm_vec)
        return out

    # Reuse the v2 objective (same alignment / predictive-coding / confound terms).
    compute_losses = CogAlignV2.compute_losses


def default_adjacency(n_channels: int, k: int = 8, seed: int = 0) -> np.ndarray:
    """Fallback electrode adjacency when a real montage is unavailable.

    Builds a banded (neighbouring-index) symmetric adjacency as a placeholder so
    the graph conv is runnable; replace with :func:`cogalign.graph.knn_adjacency`
    on real 3-D electrode positions for the reported results.
    """
    A = np.zeros((n_channels, n_channels), dtype=np.float32)
    for i in range(n_channels):
        for j in range(max(0, i - k // 2), min(n_channels, i + k // 2 + 1)):
            if i != j:
                A[i, j] = 1.0
    return normalize_adjacency(A) if False else A  # return raw; RegionGraphConv normalizes
