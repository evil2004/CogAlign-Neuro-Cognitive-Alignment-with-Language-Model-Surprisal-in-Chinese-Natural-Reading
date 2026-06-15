#!/usr/bin/env python
"""Paired significance tests for the surprisal experiment (Phase 7 / task 8.2).

Loads per-model TEST predictions (subject, pred, true) saved by run_surprisal.py
and computes, for each comparison, the paired subject-level bootstrap difference
in Spearman correlation with a two-sided p-value, then applies Holm correction.
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
RUN = sys.argv[1] if len(sys.argv) > 1 else "surprisal_blocked_fold0"
TBL = ROOT / "results" / "tables"


def load(model):
    d = np.load(TBL / f"{RUN}_preds_{model}.npz")
    return d["subject"], d["pred"], d["true"]


def boot_diff(subj, predA, predB, true, n=2000, seed=2026):
    rng = np.random.default_rng(seed)
    groups = np.unique(subj)
    obs = spearmanr(predA, true).correlation - spearmanr(predB, true).correlation
    diffs = []
    for _ in range(n):
        samp = rng.choice(groups, size=len(groups), replace=True)
        m = np.concatenate([np.flatnonzero(subj == g) for g in samp])
        if np.unique(predA[m]).size < 2 or np.unique(predB[m]).size < 2 or np.unique(true[m]).size < 2:
            continue
        diffs.append(spearmanr(predA[m], true[m]).correlation - spearmanr(predB[m], true[m]).correlation)
    diffs = np.asarray(diffs)
    # two-sided p: fraction of bootstrap diffs crossing 0
    p = 2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return float(obs), float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975)), float(min(p, 1.0))


def holm(pvals):
    order = np.argsort(pvals); m = len(pvals); adj = np.empty(m)
    run_max = 0.0
    for rank, i in enumerate(order):
        v = (m - rank) * pvals[i]
        run_max = max(run_max, v); adj[i] = min(run_max, 1.0)
    return adj


def main():
    models = ["CogAlign_fusion", "CogAlign_eeg_only", "CogAlign_eye_only",
              "control_label_shuffled", "control_shuffled_eeg"]
    avail = {m: load(m) for m in models if (TBL / f"{RUN}_preds_{m}.npz").exists()}
    subj, _, true = next(iter(avail.values()))
    comps = [("CogAlign_fusion", "control_shuffled_eeg"),
             ("CogAlign_fusion", "control_label_shuffled"),
             ("CogAlign_eeg_only", "control_shuffled_eeg"),
             ("CogAlign_fusion", "CogAlign_eeg_only"),
             ("CogAlign_fusion", "CogAlign_eye_only"),
             ("CogAlign_eeg_only", "CogAlign_eye_only")]
    rows = []
    for a, b in comps:
        if a not in avail or b not in avail:
            continue
        sa, pa, ta = avail[a]; sb, pb, tb = avail[b]
        obs, lo, hi, p = boot_diff(sa, pa, pb, ta)
        rows.append({"comparison": f"{a}_vs_{b}", "delta_spearman": obs,
                     "ci_low": lo, "ci_high": hi, "p_value": p})
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df["p_value"].to_numpy())
    df["significant_holm_0.05"] = df["p_holm"] < 0.05
    out = TBL / f"{RUN}_significance.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
