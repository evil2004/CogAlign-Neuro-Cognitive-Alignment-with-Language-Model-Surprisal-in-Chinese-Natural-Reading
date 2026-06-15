"""Tests for the Phase 4 model extension (spec tasks 5.1, 5.2, 5.3).

Covers:
- 5.1: CogAlign-Load reuses the existing EEG/Eye encoders and gated fusion
  (no duplicate encoders; `CogAlignLoad` is the same framework).
- 5.2: cognitive-load logits from EEG-only, Eye-only AND fused embeddings, with
  the legacy `cogload_logits` key preserved (mapped to the fused branch).
- 5.3: optional semantic-shift regression head and optional language-alignment
  objective (toggleable), with subject-adversarial loss kept as nuisance removal.

Critical leak-free invariant: the cognitive-load and semantic-shift heads
consume EEG/Eye-derived embeddings ONLY (input width == embed_dim) and their
forward path takes no text/BERT argument by construction.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import torch

# Make src/ importable without requiring installation.
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cogalign.model import CogAlign, CogAlignLoad, linear_cka  # noqa: E402


EMBED = 16
N_EYE = 9
N_CH = 8
N_TIME = 8
N_SUBJ = 4
BATCH = 6
TEXT_DIM = 12


def _batch():
    g = torch.Generator().manual_seed(0)
    eeg = torch.randn(BATCH, N_CH, N_TIME, generator=g)
    eye = torch.randn(BATCH, N_EYE, generator=g)
    text_pos = torch.randn(BATCH, TEXT_DIM, generator=g)
    text_neg = torch.randn(BATCH, TEXT_DIM, generator=g)
    return eeg, eye, text_pos, text_neg


def _model(**kw):
    return CogAlign(
        n_eye_features=N_EYE,
        n_subjects=N_SUBJ,
        embed_dim=EMBED,
        text_dim=TEXT_DIM,
        n_channels=N_CH,
        **kw,
    )


# ---------------------------------------------------------------------------
# 5.1 reuse encoders / one framework
# ---------------------------------------------------------------------------

def test_cogalign_load_is_same_framework_reusing_encoders():
    assert CogAlignLoad is CogAlign
    model = _model()
    # Encoders/fusion are reused (single shared framework, not duplicated).
    assert hasattr(model, "eeg_encoder")
    assert hasattr(model, "eye_encoder")
    assert hasattr(model, "fuse_gate")
    assert hasattr(model, "pair_head")
    # Exactly one EEG encoder and one Eye encoder instance.
    eeg_encoders = [m for m in model.modules() if type(m).__name__ == "EEGEncoder"]
    eye_encoders = [m for m in model.modules() if type(m).__name__ == "EyeEncoder"]
    assert len(eeg_encoders) == 1
    assert len(eye_encoders) == 1


def test_existing_forward_keys_preserved():
    model = _model()
    eeg, eye, text_pos, text_neg = _batch()
    out = model(eeg, eye, text_pos, text_neg)
    for key in (
        "eeg_z", "eye_z", "fused_z", "eye_conf", "fusion_gate", "chan_attn",
        "text_pos_z", "pair_pos", "text_neg_z", "pair_neg",
        "cogload_logits", "subject_logits",
    ):
        assert key in out, f"missing back-compat key {key}"
    assert out["pair_pos"].shape == (BATCH,)
    assert out["subject_logits"].shape == (BATCH, N_SUBJ)


# ---------------------------------------------------------------------------
# 5.2 cognitive-load heads from eeg / eye / fused
# ---------------------------------------------------------------------------

def test_cogload_heads_for_each_branch_shapes():
    model = _model(n_load_classes=3)
    eeg, eye, text_pos, text_neg = _batch()
    out = model(eeg, eye, text_pos, text_neg)
    for key in ("cogload_logits_eeg", "cogload_logits_eye", "cogload_logits_fused"):
        assert key in out
        assert out[key].shape == (BATCH, 3)
    # Back-compat: cogload_logits maps to the fused branch.
    assert torch.equal(out["cogload_logits"], out["cogload_logits_fused"])


def test_cogload_logits_method_runs_on_each_embedding():
    model = _model()
    eeg, eye, _, _ = _batch()
    enc = model.encode(eeg, eye)
    cog = model.cogload_logits(enc["eeg_z"], enc["eye_z"], enc["fused_z"])
    assert set(cog) == {"cogload_logits_eeg", "cogload_logits_eye", "cogload_logits_fused"}
    for v in cog.values():
        assert v.shape == (BATCH, 3)


def test_cogload_heads_consume_embed_dim_only_never_text():
    """By construction: each load head input width == embed_dim (not text_dim),
    and the cogload forward path takes no text/BERT argument."""
    model = _model()
    for head in (model.cogload_head, model.cogload_head_eeg, model.cogload_head_eye):
        assert head.in_features == EMBED
        assert head.in_features != TEXT_DIM
    # The cogload computation path accepts only neuro embeddings.
    params = list(inspect.signature(model.cogload_logits).parameters)
    assert params == ["eeg_z", "eye_z", "fused_z"]
    assert not any("text" in p or "bert" in p for p in params)


# ---------------------------------------------------------------------------
# 5.3 optional regression + alignment objectives, subject = nuisance only
# ---------------------------------------------------------------------------

def test_semantic_shift_head_toggle_off_by_default():
    model = _model()
    assert model.use_semantic_shift is False
    eeg, eye, text_pos, text_neg = _batch()
    out = model(eeg, eye, text_pos, text_neg)
    assert "semantic_shift_pred" not in out


def test_semantic_shift_head_toggle_on():
    model = _model(use_semantic_shift=True)
    eeg, eye, text_pos, text_neg = _batch()
    out = model(eeg, eye, text_pos, text_neg)
    for key in ("semantic_shift_pred", "semantic_shift_pred_eeg", "semantic_shift_pred_eye"):
        assert key in out
        assert out[key].shape == (BATCH,)
    # Regression heads also read embed_dim-width neuro embeddings only.
    for head in (model.shift_head, model.shift_head_eeg, model.shift_head_eye):
        assert head.in_features == EMBED
        assert head.in_features != TEXT_DIM
    params = list(inspect.signature(model.predict_semantic_shift).parameters)
    assert params == ["eeg_z", "eye_z", "fused_z"]


def test_alignment_toggle_exposes_normalized_embeddings():
    model_off = _model()
    eeg, eye, text_pos, text_neg = _batch()
    out_off = model_off(eeg, eye, text_pos, text_neg)
    assert "align_fused" not in out_off

    model_on = _model(use_alignment=True)
    out_on = model_on(eeg, eye, text_pos, text_neg)
    for key in ("align_eeg", "align_eye", "align_fused", "align_text"):
        assert key in out_on
        assert out_on[key].shape == (BATCH, EMBED)
        # L2-normalized rows.
        norms = out_on[key].norm(dim=1)
        assert torch.allclose(norms, torch.ones(BATCH), atol=1e-4)


def test_alignment_loss_helpers_run():
    model = _model()
    eeg, eye, _, _ = _batch()
    enc = model.encode(eeg, eye)
    text_z = model.text_encode(_batch()[2])
    loss_nce = model.alignment_loss(enc, text_z, temperature=0.1, use_cka=False)
    loss_cka = model.alignment_loss(enc, text_z, use_cka=True)
    assert loss_nce.ndim == 0 and torch.isfinite(loss_nce)
    assert loss_cka.ndim == 0 and torch.isfinite(loss_cka)


def test_linear_cka_self_alignment_is_one():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(10, EMBED, generator=g)
    assert torch.allclose(linear_cka(x, x), torch.tensor(1.0), atol=1e-4)


def test_subject_head_uses_gradient_reversal_nuisance_only():
    """Subject id is an adversarial nuisance target: gradients reaching the
    fused embedding through the subject head are negated (gradient reversal)."""
    model = _model(subject_grl_lambda=1.0)
    eeg, eye, text_pos, _ = _batch()
    enc = model.encode(eeg, eye)
    fused = enc["fused_z"].detach().clone().requires_grad_(True)
    from cogalign.model import grad_reverse

    logits = model.subject_head(grad_reverse(fused, model.subject_grl_lambda))
    target = torch.zeros(BATCH, dtype=torch.long)
    loss = torch.nn.functional.cross_entropy(logits, target)
    grad_rev = torch.autograd.grad(loss, fused, retain_graph=True)[0].clone()
    # Compare against the same head WITHOUT reversal: gradient sign is flipped.
    fused2 = enc["fused_z"].detach().clone().requires_grad_(True)
    logits2 = model.subject_head(fused2)
    loss2 = torch.nn.functional.cross_entropy(logits2, target)
    grad_plain = torch.autograd.grad(loss2, fused2)[0]
    assert torch.allclose(grad_rev, -grad_plain, atol=1e-5)
