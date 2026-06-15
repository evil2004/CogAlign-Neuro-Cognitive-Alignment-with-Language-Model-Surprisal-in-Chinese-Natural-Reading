"""Row-level LLM surprisal / predictability labels (Iteration 1).

This module computes a stronger, standard reading-cognition target than the
sentence-level cosine ``semantic_shift``: the **surprisal** of each naturally
read text row under a Chinese causal language model, conditioned on the
preceding reading context within the same run.

    surprisal(row_i) = mean over tokens t in row_i of
                       -log p_LM(t | preceding context + earlier tokens of row_i)

Surprisal theory (Hale 2001; Levy 2008) predicts that less predictable (higher
surprisal) words demand more processing effort, which is reflected in longer
reading times and larger N400-style EEG responses. It is therefore a
well-motivated cognitive-load target for EEG/Eye decoding.

LEAKAGE CONTRACT
----------------
Surprisal is derived from the *text* and is used ONLY as a prediction target /
label. It is never fed to the EEG/Eye encoder. Like ``semantic_shift`` it lives
in the label space; ``n_char`` and raw reading duration remain forbidden model
inputs. The model used here is frozen and used purely to score text.

The default model ``uer/gpt2-chinese-cluecorpussmall`` is a true left-to-right
(causal) LM, which gives genuine surprisal. If it is unavailable offline, a
masked-LM pseudo-log-likelihood proxy from ``bert-base-chinese`` is used and the
``method`` field in the cache is set accordingly so the distinction is explicit.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_CAUSAL_MODEL = "uer/gpt2-chinese-cluecorpussmall"
DEFAULT_MLM_MODEL = "bert-base-chinese"
# Number of preceding context tokens kept when scoring a row (sliding window).
DEFAULT_CONTEXT_TOKENS = 192
# Cache location (combined CSV keyed by book/run/row_idx).
CACHE_SUBDIR = "surprisal"


@dataclass
class SurprisalResult:
    """Container for the computed per-row surprisal table and its provenance."""

    table: pd.DataFrame  # columns: book, run, row_idx, surprisal, n_tokens
    model_name: str
    method: str  # "causal_lm" or "mlm_pseudo_ll"


def _row_key(book: str, run: int, row_idx: int) -> tuple[str, int, int]:
    return (str(book), int(run), int(row_idx))


def _unique_rows(meta: pd.DataFrame) -> pd.DataFrame:
    """Unique (book, run, row_idx, text) rows (text is shared across subjects)."""
    cols = ["book", "run", "row_idx", "text"]
    uniq = meta[cols].drop_duplicates(["book", "run", "row_idx"]).copy()
    uniq["book"] = uniq["book"].astype(str)
    uniq["run"] = uniq["run"].astype(int)
    uniq["row_idx"] = uniq["row_idx"].astype(int)
    uniq["text"] = uniq["text"].astype(str)
    return uniq.sort_values(["book", "run", "row_idx"]).reset_index(drop=True)


def _cache_path(cache_dir: Path, model_name: str, context_tokens: int) -> Path:
    tag = hashlib.md5(f"{model_name}|ctx{context_tokens}".encode()).hexdigest()[:10]
    return Path(cache_dir) / CACHE_SUBDIR / f"surprisal_{tag}.csv"


# ---------------------------------------------------------------------------
# Causal-LM surprisal
# ---------------------------------------------------------------------------

def _compute_causal_surprisal(
    uniq: pd.DataFrame,
    model_name: str,
    context_tokens: int,
    device: str,
) -> pd.DataFrame:
    """Mean per-token surprisal (nats) under a causal LM, with prior-row context."""
    import torch
    from transformers import AutoModelForCausalLM, BertTokenizerFast

    tokenizer = BertTokenizerFast.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval().to(device)

    records: list[dict] = []
    # Group by reading sequence (book, run); accumulate context token ids.
    for (book, run), group in uniq.groupby(["book", "run"], sort=False):
        ctx_ids: list[int] = []
        for _, row in group.sort_values("row_idx").iterrows():
            text = row["text"].strip()
            tgt_ids = tokenizer.encode(text, add_special_tokens=False) if text else []
            if not tgt_ids:
                records.append(
                    {"book": book, "run": int(run), "row_idx": int(row["row_idx"]),
                     "surprisal": np.nan, "n_tokens": 0}
                )
                continue
            window = ctx_ids[-context_tokens:]
            # Ensure at least one leading context position so the first target
            # token is predicted from *something* (use [CLS] if no prior text).
            if not window:
                window = [tokenizer.cls_token_id]
            input_ids = window + tgt_ids
            n_tgt = len(tgt_ids)
            with torch.no_grad():
                ids = torch.tensor([input_ids], device=device)
                logits = model(ids).logits[0]  # (L, V)
                log_probs = torch.log_softmax(logits.float(), dim=-1)
                # Token at position p is predicted by logits at position p-1.
                tgt_positions = range(len(input_ids) - n_tgt, len(input_ids))
                nll = 0.0
                for p in tgt_positions:
                    nll += -log_probs[p - 1, input_ids[p]].item()
                surprisal = nll / n_tgt
            records.append(
                {"book": book, "run": int(run), "row_idx": int(row["row_idx"]),
                 "surprisal": float(surprisal), "n_tokens": int(n_tgt)}
            )
            ctx_ids.extend(tgt_ids)
    return pd.DataFrame.from_records(records)


# ---------------------------------------------------------------------------
# MLM pseudo-log-likelihood fallback
# ---------------------------------------------------------------------------

def _compute_mlm_surprisal(
    uniq: pd.DataFrame,
    model_name: str,
    device: str,
) -> pd.DataFrame:
    """Pseudo-surprisal from a masked LM (mean masked-token NLL).

    Fallback only. Each token is masked in turn and scored from the bidirectional
    context of its own row; this is a predictability proxy, not true left-to-right
    surprisal, and is flagged as ``mlm_pseudo_ll`` in the cache.
    """
    import torch
    from transformers import AutoModelForMaskedLM, BertTokenizerFast

    tokenizer = BertTokenizerFast.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name)
    model.eval().to(device)
    mask_id = tokenizer.mask_token_id

    records: list[dict] = []
    for _, row in uniq.iterrows():
        text = row["text"].strip()
        ids = tokenizer.encode(text, add_special_tokens=True) if text else []
        # Exclude [CLS]/[SEP] from scoring.
        score_positions = list(range(1, len(ids) - 1))
        if not score_positions:
            records.append(
                {"book": row["book"], "run": int(row["run"]), "row_idx": int(row["row_idx"]),
                 "surprisal": np.nan, "n_tokens": 0}
            )
            continue
        with torch.no_grad():
            nll = 0.0
            for p in score_positions:
                masked = list(ids)
                masked[p] = mask_id
                logits = model(torch.tensor([masked], device=device)).logits[0, p]
                lp = torch.log_softmax(logits.float(), dim=-1)
                nll += -lp[ids[p]].item()
            surprisal = nll / len(score_positions)
        records.append(
            {"book": row["book"], "run": int(row["run"]), "row_idx": int(row["row_idx"]),
             "surprisal": float(surprisal), "n_tokens": int(len(score_positions))}
        )
    return pd.DataFrame.from_records(records)


def compute_row_surprisal(
    meta: pd.DataFrame,
    cache_dir: Path | str,
    model_name: str = DEFAULT_CAUSAL_MODEL,
    context_tokens: int = DEFAULT_CONTEXT_TOKENS,
    device: str = "cpu",
    overwrite: bool = False,
) -> SurprisalResult:
    """Compute (and cache) per-row surprisal for every row in ``meta``.

    Returns a :class:`SurprisalResult` whose ``table`` has one row per unique
    ``(book, run, row_idx)``. Results are cached as CSV so re-runs are cheap and
    reproducible.
    """
    cache_dir = Path(cache_dir)
    uniq = _unique_rows(meta)

    method = "causal_lm"
    used_model = model_name
    cache_path = _cache_path(cache_dir, model_name, context_tokens)
    if cache_path.exists() and not overwrite:
        table = pd.read_csv(cache_path)
        meta_path = cache_path.with_suffix(".json")
        if meta_path.exists():
            info = json.loads(meta_path.read_text())
            method = info.get("method", method)
            used_model = info.get("model_name", used_model)
        return SurprisalResult(table=table, model_name=used_model, method=method)

    try:
        table = _compute_causal_surprisal(uniq, model_name, context_tokens, device)
    except Exception as exc:  # offline / model unavailable -> MLM fallback
        print(f"[surprisal] causal LM '{model_name}' unavailable ({exc}); "
              f"falling back to MLM pseudo-LL '{DEFAULT_MLM_MODEL}'.", flush=True)
        table = _compute_mlm_surprisal(uniq, DEFAULT_MLM_MODEL, device)
        method = "mlm_pseudo_ll"
        used_model = DEFAULT_MLM_MODEL

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(cache_path, index=False)
    cache_path.with_suffix(".json").write_text(
        json.dumps(
            {
                "model_name": used_model,
                "method": method,
                "context_tokens": context_tokens,
                "formula": "mean_token(-log p_LM(token | preceding context))",
                "n_rows": int(len(table)),
                "n_valid": int(table["surprisal"].notna().sum()),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return SurprisalResult(table=table, model_name=used_model, method=method)


def attach_surprisal(meta: pd.DataFrame, result: SurprisalResult) -> pd.DataFrame:
    """Merge per-row surprisal onto ``meta`` (row-aligned), adding ``surprisal``."""
    out = meta.copy()
    out["book"] = out["book"].astype(str)
    out["run"] = out["run"].astype(int)
    out["row_idx"] = out["row_idx"].astype(int)
    merged = out.merge(
        result.table[["book", "run", "row_idx", "surprisal"]],
        on=["book", "run", "row_idx"],
        how="left",
    )
    return merged
