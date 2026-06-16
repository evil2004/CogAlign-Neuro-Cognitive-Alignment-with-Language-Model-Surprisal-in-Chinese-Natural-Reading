from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .confound import ConfoundAdversary, orthogonality_penalty
from .subject_adapt import SubjectFiLM


class GradientReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float) -> torch.Tensor:
    return GradientReverse.apply(x, lambd)


class EEGEncoder(nn.Module):
    def __init__(self, n_channels: int = 128, embed_dim: int = 128):
        super().__init__()
        self.channel_score = nn.Sequential(
            nn.Linear(n_channels, n_channels),
            nn.Tanh(),
            nn.Linear(n_channels, n_channels),
        )
        self.temporal = nn.Sequential(
            nn.Conv1d(n_channels, n_channels, kernel_size=9, padding=4, groups=n_channels),
            nn.Conv1d(n_channels, 96, kernel_size=1),
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.Conv1d(96, 96, kernel_size=7, padding=3, groups=96),
            nn.Conv1d(96, 128, kernel_size=1),
            nn.BatchNorm1d(128),
            nn.GELU(),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=128,
            nhead=4,
            dim_feedforward=256,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=1)
        self.out = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, embed_dim))

    def forward(self, eeg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        desc = eeg.abs().mean(dim=2)
        chan_attn = torch.softmax(self.channel_score(desc), dim=1)
        x = eeg * chan_attn.unsqueeze(-1)
        h = self.temporal(x).transpose(1, 2)
        h = self.transformer(h)
        pooled = h.mean(dim=1)
        return self.out(pooled), chan_attn


class EyeEncoder(nn.Module):
    def __init__(self, n_features: int, embed_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, embed_dim),
        )
        self.confidence = nn.Sequential(nn.Linear(n_features, 32), nn.GELU(), nn.Linear(32, 1), nn.Sigmoid())

    def forward(self, eye: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.net(eye), self.confidence(eye)


class CogAlign(nn.Module):
    """The one linked CogAlign framework (a.k.a. CogAlign-Load).

    EEG encoder + Eye encoder + frozen BERT/text projection + confidence-gated
    fusion + pair scorer, with the cognitive-load capability as a first-class
    part of the same framework. The cognitive-load and semantic-shift heads
    consume EEG/Eye-derived embeddings ONLY (never the BERT/text projection),
    and subject identity is used solely as an adversarial nuisance target via
    gradient reversal.
    """

    def __init__(
        self,
        n_eye_features: int,
        n_subjects: int,
        embed_dim: int = 128,
        text_dim: int = 768,
        n_channels: int = 128,
        use_eeg: bool = True,
        use_eye: bool = True,
        subject_grl_lambda: float = 0.2,
        n_load_classes: int = 3,
        use_semantic_shift: bool = False,
        use_alignment: bool = False,
        use_subject_film: bool = False,
        use_confound: bool = False,
        n_confounds: int = 0,
        confound_grl_lambda: float = 1.0,
        fusion: str = "gate",
    ):
        super().__init__()
        self.use_eeg = use_eeg
        self.use_eye = use_eye
        # Fusion mode. "gate" = legacy convex confidence gate (g*eeg+(1-g)*eye);
        # "concat" = capacity-preserving concat->MLP so the fused embedding can
        # represent EEG fully PLUS eye as additive info (fusion >= EEG-only).
        self.fusion = fusion
        self.subject_grl_lambda = subject_grl_lambda
        self.embed_dim = embed_dim
        self.n_load_classes = n_load_classes
        self.use_semantic_shift = use_semantic_shift
        self.use_alignment = use_alignment
        # CogAlign v2 modules (default OFF -> behaviour identical to v1).
        self.use_subject_film = use_subject_film
        self.use_confound = use_confound
        # Subject-conditional FiLM (module 4): identity at init, so enabling it
        # cannot perturb a freshly-initialized encoder. Conditions on subject
        # identity for ADAPTATION only -- subject id is never a prediction input.
        if use_subject_film:
            self.subject_film = SubjectFiLM(n_subjects, feature_dim=embed_dim)
        # Confound adversary (module 5): confounds enter ONLY here, never encode().
        if use_confound:
            if n_confounds <= 0:
                raise ValueError("use_confound=True requires n_confounds > 0")
            self.confound_adversary = ConfoundAdversary(embed_dim, n_confounds, lambd=confound_grl_lambda)
        self.eeg_encoder = EEGEncoder(n_channels=n_channels, embed_dim=embed_dim)
        self.eye_encoder = EyeEncoder(n_eye_features, embed_dim=embed_dim)
        self.text_proj = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, embed_dim))
        self.fuse_gate = nn.Sequential(nn.Linear(embed_dim * 2 + 1, 64), nn.GELU(), nn.Linear(64, 1), nn.Sigmoid())
        # Concat-fusion projection (used when fusion="concat"): residual on EEG so
        # at init fused ~= eeg_z (cannot underperform EEG-only by construction).
        self.fuse_concat = nn.Sequential(
            nn.Linear(embed_dim * 2 + 1, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim))
        nn.init.zeros_(self.fuse_concat[-1].weight); nn.init.zeros_(self.fuse_concat[-1].bias)
        self.pair_head = nn.Sequential(
            nn.Linear(embed_dim * 4, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
        )
        # Cognitive-load heads. Each consumes a single neuro-cognitive embedding
        # of width `embed_dim` (EEG-only, Eye-only or fused) and NEVER text.
        # `cogload_head` is the fused head; the legacy `cogload_logits` output
        # key maps to it for back-compat with training/eval code.
        self.cogload_head = nn.Linear(embed_dim, n_load_classes)
        self.cogload_head_eeg = nn.Linear(embed_dim, n_load_classes)
        self.cogload_head_eye = nn.Linear(embed_dim, n_load_classes)
        # Optional continuous semantic-shift regression heads (EEG/Eye/fused).
        if use_semantic_shift:
            self.shift_head = nn.Linear(embed_dim, 1)
            self.shift_head_eeg = nn.Linear(embed_dim, 1)
            self.shift_head_eye = nn.Linear(embed_dim, 1)
        self.subject_head = nn.Sequential(nn.Linear(embed_dim, 64), nn.GELU(), nn.Linear(64, n_subjects))

    def encode(
        self,
        eeg: torch.Tensor,
        eye: torch.Tensor,
        subject_idx: torch.Tensor | None = None,
        subject_vec: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        eeg_z, chan_attn = self.eeg_encoder(eeg)
        eye_z, eye_conf = self.eye_encoder(eye)
        if not self.use_eeg:
            eeg_z = torch.zeros_like(eeg_z)
        if not self.use_eye:
            eye_z = torch.zeros_like(eye_z)
            eye_conf = torch.zeros_like(eye_conf)
        gate_in = torch.cat([eeg_z, eye_z, eye_conf], dim=1)
        gate = self.fuse_gate(gate_in)
        if self.fusion == "concat":
            # Residual concat fusion: fused = eeg_z + MLP([eeg.detach, eye, conf]).
            # Zero-init final layer => fused == eeg_z at start. The residual sees a
            # DETACHED eeg context, so the eye-driven gradient cannot perturb the
            # EEG encoder away from its EEG-only optimum (the cause of the gate's
            # underperformance); EEG still trains via the main eeg_z term.
            res_in = torch.cat([eeg_z.detach(), eye_z, eye_conf], dim=1)
            fused = eeg_z + self.fuse_concat(res_in)
        else:
            fused = gate * eeg_z + (1.0 - gate) * eye_z
        if self.use_eeg and not self.use_eye:
            fused = eeg_z
        elif self.use_eye and not self.use_eeg:
            fused = eye_z
        # Subject-conditional FiLM adaptation (module 4). Modulates the shared
        # embedding by subject identity (train) or an amortized calibration code
        # (held-out subject). Identity at init -> no perturbation when untrained.
        if self.use_subject_film and (subject_idx is not None or subject_vec is not None):
            fused = self.subject_film(fused, subject_idx=subject_idx, subject_vec=subject_vec)
        return {
            "eeg_z": eeg_z,
            "eye_z": eye_z,
            "fused_z": fused,
            "eye_conf": eye_conf,
            "fusion_gate": gate,
            "chan_attn": chan_attn,
        }

    def text_encode(self, text: torch.Tensor) -> torch.Tensor:
        return self.text_proj(text)

    def confound_loss(self, fused_z: torch.Tensor, confounds: torch.Tensor) -> torch.Tensor:
        """Confound-aware penalty (module 5): GRL adversary + orthogonality.

        Confounds (n_char/dur/position/fixation_count) enter ONLY here -- never
        the encoder. The adversary's reversed gradient removes confound-decodable
        information from ``fused_z``; the orthogonality term linearly decorrelates
        the embedding from the confounds. Returns 0 if the confound module is off.
        """
        if not self.use_confound:
            return fused_z.new_zeros(())
        return self.confound_adversary(fused_z, confounds) + orthogonality_penalty(fused_z, confounds)

    def pair_logit(self, neuro_z: torch.Tensor, text_z: torch.Tensor) -> torch.Tensor:
        neuro = F.normalize(neuro_z, dim=1)
        text = F.normalize(text_z, dim=1)
        x = torch.cat([neuro, text, (neuro - text).abs(), neuro * text], dim=1)
        return self.pair_head(x).squeeze(1)

    def cogload_logits(
        self, eeg_z: torch.Tensor, eye_z: torch.Tensor, fused_z: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Cognitive-load logits from EEG/Eye/fused embeddings only.

        Takes ONLY neuro-cognitive embeddings (no text/BERT argument exists by
        construction), so the evaluated load classifier can never read the
        language target. Exposes per-branch logits for modality ablation.
        """
        return {
            "cogload_logits_eeg": self.cogload_head_eeg(eeg_z),
            "cogload_logits_eye": self.cogload_head_eye(eye_z),
            "cogload_logits_fused": self.cogload_head(fused_z),
        }

    def predict_semantic_shift(
        self, eeg_z: torch.Tensor, eye_z: torch.Tensor, fused_z: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Continuous semantic-shift regression from EEG/Eye/fused embeddings only."""
        if not self.use_semantic_shift:
            return {}
        return {
            "semantic_shift_pred": self.shift_head(fused_z).squeeze(-1),
            "semantic_shift_pred_eeg": self.shift_head_eeg(eeg_z).squeeze(-1),
            "semantic_shift_pred_eye": self.shift_head_eye(eye_z).squeeze(-1),
        }

    def alignment_embeddings(
        self, enc: dict[str, torch.Tensor], text_z: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """L2-normalized neuro/text embeddings for language-alignment objectives.

        The text side is the frozen-BERT projection (`text_proj`); BERT itself is
        never fine-tuned here. Returned vectors feed InfoNCE / correlation /
        RSA-CKA alignment between neuro-cognitive embeddings and the text space.
        """
        return {
            "align_eeg": F.normalize(enc["eeg_z"], dim=1),
            "align_eye": F.normalize(enc["eye_z"], dim=1),
            "align_fused": F.normalize(enc["fused_z"], dim=1),
            "align_text": F.normalize(text_z, dim=1),
        }

    def alignment_loss(
        self,
        enc: dict[str, torch.Tensor],
        text_z: torch.Tensor,
        temperature: float = 0.1,
        use_cka: bool = False,
    ) -> torch.Tensor:
        """Language-alignment objective between neuro embeddings and text projection.

        Defaults to mean InfoNCE over EEG/Eye/fused vs text; with `use_cka=True`
        returns a linear-CKA misalignment (1 - CKA) on the fused branch.
        """
        if use_cka:
            return 1.0 - linear_cka(enc["fused_z"], text_z)
        return (
            info_nce(enc["eeg_z"], text_z, temperature)
            + info_nce(enc["eye_z"], text_z, temperature)
            + info_nce(enc["fused_z"], text_z, temperature)
        ) / 3.0

    def forward(self, eeg: torch.Tensor, eye: torch.Tensor, text_pos: torch.Tensor, text_neg: torch.Tensor | None = None, subject_idx: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        enc = self.encode(eeg, eye, subject_idx=subject_idx)
        text_pos_z = self.text_encode(text_pos)
        out = dict(enc)
        out["text_pos_z"] = text_pos_z
        out["pair_pos"] = self.pair_logit(enc["fused_z"], text_pos_z)
        if text_neg is not None:
            text_neg_z = self.text_encode(text_neg)
            out["text_neg_z"] = text_neg_z
            out["pair_neg"] = self.pair_logit(enc["fused_z"], text_neg_z)
        # Cognitive-load logits per branch (EEG/Eye/fused). `cogload_logits`
        # remains the fused logits for back-compat with training.py/evaluate.
        cog = self.cogload_logits(enc["eeg_z"], enc["eye_z"], enc["fused_z"])
        out.update(cog)
        out["cogload_logits"] = cog["cogload_logits_fused"]
        if self.use_semantic_shift:
            out.update(self.predict_semantic_shift(enc["eeg_z"], enc["eye_z"], enc["fused_z"]))
        if self.use_alignment:
            out.update(self.alignment_embeddings(enc, text_pos_z))
        out["subject_logits"] = self.subject_head(grad_reverse(enc["fused_z"], self.subject_grl_lambda))
        return out


def info_nce(a: torch.Tensor, b: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    a = F.normalize(a, dim=1)
    b = F.normalize(b, dim=1)
    logits = a @ b.t() / temperature
    labels = torch.arange(a.shape[0], device=a.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Linear Centered Kernel Alignment between two representation matrices.

    Used as an optional correlation/RSA-style alignment score between
    neuro-cognitive embeddings and the frozen-BERT text projection. Returns a
    value in [0, 1]; 1 means perfectly aligned representation geometries.
    """
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    xy = (x.t() @ y).pow(2).sum()
    xx = (x.t() @ x).pow(2).sum()
    yy = (y.t() @ y).pow(2).sum()
    return xy / (torch.sqrt(xx * yy) + 1e-8)


# CogAlign-Load is the same one linked framework with the cognitive-load branch
# as a first-class capability; the alias documents that intent without
# duplicating encoders/fusion.
CogAlignLoad = CogAlign
