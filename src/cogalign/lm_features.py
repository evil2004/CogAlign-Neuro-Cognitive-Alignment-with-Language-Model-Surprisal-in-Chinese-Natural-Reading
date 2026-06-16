"""Multi-layer LM features for the CogAlign v2 LM-context encoder (module 2).

Beyond the single ``surprisal`` scalar, the LM side of CogAlign v2 consumes a
joint linguistic representation per read row:
  * per-LAYER mean-pooled hidden states  -> (n_layers, hidden_dim)
  * next-token ENTROPY (mean over the row's target tokens) -> predictive
    uncertainty, complementary to surprisal (prediction error)
  * surprisal (reused from :mod:`cogalign.surprisal`)

The per-layer stack feeds the learnable :class:`cogalign.alignment.LayerAttention`
so the model *discovers* which layer aligns with the neural signal (turning the
post-hoc CKA peak into an end-to-end mechanism), and serves as the LM "sequence"
that EEG time windows cross-attend over.

LEAKAGE CONTRACT (audit item D)
-------------------------------
Features are a deterministic function of the TEXT only, computed per
``(book, run, row_idx)`` over the reading-order context -- exactly like
surprisal. They are SPLIT-AGNOSTIC and carry no subject/EEG information, so
caching them globally before splitting cannot leak. They are LM-side targets /
context, never EEG/Eye encoder inputs.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .surprisal import DEFAULT_CAUSAL_MODEL, DEFAULT_CONTEXT_TOKENS, _unique_rows

CACHE_SUBDIR = "lm_features"


@dataclass
class LMFeatureResult:
    keys: pd.DataFrame            # columns: book, run, row_idx (row-aligned to arrays)
    layer_feats: np.ndarray       # (N, n_layers, hidden_dim) mean-pooled hidden states
    entropy: np.ndarray           # (N,) mean next-token entropy (nats)
    surprisal: np.ndarray         # (N,) mean per-token surprisal (nats)
    n_tokens: np.ndarray          # (N,)
    model_name: str
    n_layers: int
    hidden_dim: int


def _cache_path(cache_dir: Path, model_name: str, context_tokens: int) -> Path:
    tag = hashlib.md5(f"{model_name}|ctx{context_tokens}|alllayers".encode()).hexdigest()[:10]
    return Path(cache_dir) / CACHE_SUBDIR / f"lmfeat_{tag}.npz"


def entropy_from_logprobs(log_probs: np.ndarray) -> float:
    """Shannon entropy (nats) of one next-token distribution given log-probs."""
    p = np.exp(log_probs)
    return float(-(p * log_probs).sum())


def _compute_lm_features(
    uniq: pd.DataFrame, model_name: str, context_tokens: int, device: str
) -> LMFeatureResult:
    import torch
    from transformers import AutoModelForCausalLM, BertTokenizerFast

    tokenizer = BertTokenizerFast.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, output_hidden_states=True)
    model.eval().to(device)

    keys: list[dict] = []
    feats: list[np.ndarray] = []
    entropies: list[float] = []
    surprisals: list[float] = []
    ntoks: list[int] = []
    n_layers = hidden_dim = None

    for (book, run), group in uniq.groupby(["book", "run"], sort=False):
        ctx_ids: list[int] = []
        for _, row in group.sort_values("row_idx").iterrows():
            text = row["text"].strip()
            tgt_ids = tokenizer.encode(text, add_special_tokens=False) if text else []
            rec_key = {"book": book, "run": int(run), "row_idx": int(row["row_idx"])}
            if not tgt_ids:
                keys.append(rec_key)
                feats.append(None)  # placeholder, filled after dims known
                entropies.append(np.nan)
                surprisals.append(np.nan)
                ntoks.append(0)
                continue
            window = ctx_ids[-context_tokens:] or [tokenizer.cls_token_id]
            input_ids = window + tgt_ids
            n_tgt = len(tgt_ids)
            with torch.no_grad():
                ids = torch.tensor([input_ids], device=device)
                out = model(ids)
                logits = out.logits[0]                       # (S, V)
                hs = out.hidden_states                       # tuple len L+1 of (1, S, D)
                log_probs = torch.log_softmax(logits.float(), dim=-1)
                tgt_pos = list(range(len(input_ids) - n_tgt, len(input_ids)))
                # surprisal + entropy from the position predicting each target token
                nll = 0.0
                ent = 0.0
                for p in tgt_pos:
                    lp = log_probs[p - 1]
                    nll += -lp[input_ids[p]].item()
                    ent += entropy_from_logprobs(lp.cpu().numpy())
                # per-layer mean-pooled hidden states over the target token span
                layer_vecs = np.stack(
                    [h[0, tgt_pos, :].float().mean(0).cpu().numpy() for h in hs], axis=0
                )  # (L+1, D)
            if n_layers is None:
                n_layers, hidden_dim = layer_vecs.shape
            keys.append(rec_key)
            feats.append(layer_vecs.astype(np.float32))
            entropies.append(ent / n_tgt)
            surprisals.append(nll / n_tgt)
            ntoks.append(n_tgt)
            ctx_ids.extend(tgt_ids)

    if n_layers is None:
        raise RuntimeError("No scorable rows for LM features.")
    zero = np.zeros((n_layers, hidden_dim), dtype=np.float32)
    layer_feats = np.stack([f if f is not None else zero for f in feats], axis=0)
    return LMFeatureResult(
        keys=pd.DataFrame(keys), layer_feats=layer_feats,
        entropy=np.asarray(entropies, dtype=np.float32),
        surprisal=np.asarray(surprisals, dtype=np.float32),
        n_tokens=np.asarray(ntoks, dtype=np.int32),
        model_name=model_name, n_layers=n_layers, hidden_dim=hidden_dim,
    )


def compute_lm_features(
    meta: pd.DataFrame,
    cache_dir: Path | str,
    model_name: str = DEFAULT_CAUSAL_MODEL,
    context_tokens: int = DEFAULT_CONTEXT_TOKENS,
    device: str = "cpu",
    overwrite: bool = False,
) -> LMFeatureResult:
    """Compute (and cache) per-row multi-layer LM features for ``meta``.

    Cached as a single ``.npz`` (+ JSON sidecar) keyed by model/context/layers,
    one row per unique ``(book, run, row_idx)``. Split-agnostic by construction.
    """
    cache_dir = Path(cache_dir)
    uniq = _unique_rows(meta)
    path = _cache_path(cache_dir, model_name, context_tokens)
    if path.exists() and not overwrite:
        d = np.load(path, allow_pickle=True)
        keys = pd.DataFrame({"book": d["book"], "run": d["run"], "row_idx": d["row_idx"]})
        info = json.loads(path.with_suffix(".json").read_text())
        return LMFeatureResult(
            keys=keys, layer_feats=d["layer_feats"], entropy=d["entropy"],
            surprisal=d["surprisal"], n_tokens=d["n_tokens"],
            model_name=info["model_name"], n_layers=int(info["n_layers"]),
            hidden_dim=int(info["hidden_dim"]),
        )
    res = _compute_lm_features(uniq, model_name, context_tokens, device)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, book=res.keys["book"].to_numpy(), run=res.keys["run"].to_numpy(),
        row_idx=res.keys["row_idx"].to_numpy(), layer_feats=res.layer_feats,
        entropy=res.entropy, surprisal=res.surprisal, n_tokens=res.n_tokens,
    )
    path.with_suffix(".json").write_text(json.dumps({
        "model_name": res.model_name, "context_tokens": context_tokens,
        "n_layers": res.n_layers, "hidden_dim": res.hidden_dim, "n_rows": int(len(res.keys)),
    }, indent=2))
    return res


def build_feature_index(res: LMFeatureResult, meta: pd.DataFrame) -> np.ndarray:
    """Row-aligned index mapping each ``meta`` row to its LM feature array row.

    Returns an int array ``idx`` of length ``len(meta)`` such that
    ``res.layer_feats[idx[i]]`` is the feature for ``meta`` row ``i`` (matched on
    ``(book, run, row_idx)``). Rows with no LM features map to -1.
    """
    key_to_pos = {
        (str(b), int(r), int(ri)): i
        for i, (b, r, ri) in enumerate(
            zip(res.keys["book"], res.keys["run"], res.keys["row_idx"])
        )
    }
    out = np.full(len(meta), -1, dtype=np.int64)
    for i, (b, r, ri) in enumerate(zip(meta["book"], meta["run"], meta["row_idx"])):
        out[i] = key_to_pos.get((str(b), int(r), int(ri)), -1)
    return out
