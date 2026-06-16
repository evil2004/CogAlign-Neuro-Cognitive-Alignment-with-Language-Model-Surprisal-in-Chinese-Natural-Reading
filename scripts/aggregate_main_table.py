#!/usr/bin/env python
"""Aggregate subject-disjoint per-fold metrics into the headline comparison table.

Reads the per-(fold,model) metric CSVs written by run_subject_disjoint_cv.py
(v1) and run_v2_cv.py (v2), reports per-model mean +/- std Spearman over the
held-out subjects, and paired Wilcoxon tests between models on the SAME held-out
subjects. Writes results/tables/main_table_<protocol>.csv. No test info is used
for any selection -- this is pure post-hoc aggregation of completed folds.
"""
from __future__ import annotations

import argparse
import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _load(pattern: str) -> pd.DataFrame:
    rows = [pd.read_csv(f) for f in glob.glob(str(ROOT / pattern))]
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", default="dual", choices=["dual", "loso"])
    args = ap.parse_args()
    p = args.protocol

    frames = []
    # v1: per-fold files carry the model in a column (eeg_only / eye_only / fusion).
    v1 = _load(f"results/tables/surprisal_{p}_*_metric.csv")
    if not v1.empty:
        frames.append(v1[["test_subject", "model", "spearman"]])
    # v2 / v2b / v2b-ablations: distinguish by filename so ablations (same "model"
    # column value) do not collapse together.
    import glob as _glob
    for f in _glob.glob(str(ROOT / f"results/tables/v2*_{p}_*_metric.csv")):
        d = pd.read_csv(f)
        name = Path(f).name
        base = name[: -len("_metric.csv")]  # e.g. v2b_dual_sub-04_noalign
        arch = "CogAlignV2b" if base.startswith("v2b_") else "CogAlignV2"
        m = re.search(rf"v2b?_{p}_[^_]+_(.+)$", base)
        variant = f"{arch}_{m.group(1)}" if m else arch  # append ablation tag if any
        d = d.rename(columns={"model": "_m"})
        d["model"] = variant
        frames.append(d[["test_subject", "model", "spearman"]])
    if not frames:
        print("No metric files found.")
        return
    allm = pd.concat(frames, ignore_index=True)

    summary = (allm.groupby("model")["spearman"]
               .agg(mean="mean", std="std", n="count").round(4).reset_index()
               .sort_values("mean", ascending=False))
    print(f"=== {p} subject-disjoint: per-model Spearman (mean over held-out subjects) ===")
    print(summary.to_string(index=False))

    out = ROOT / "results" / "tables" / f"main_table_{p}.csv"
    summary.to_csv(out, index=False)

    # Paired Wilcoxon between every model pair on shared held-out subjects.
    from scipy.stats import wilcoxon
    piv = allm.pivot_table(index="test_subject", columns="model", values="spearman")
    models = list(piv.columns)
    print(f"\n=== paired Wilcoxon (n shared subjects) ===")
    pairs = []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            sub = piv[[models[i], models[j]]].dropna()
            if len(sub) >= 6:
                stat, pv = wilcoxon(sub[models[i]], sub[models[j]])
                better = models[i] if sub[models[i]].mean() > sub[models[j]].mean() else models[j]
                print(f"  {models[i]} vs {models[j]}: n={len(sub)} p={pv:.4f} (higher: {better})")
                pairs.append({"a": models[i], "b": models[j], "n": len(sub),
                              "p": pv, "higher": better})
    if pairs:
        pd.DataFrame(pairs).to_csv(ROOT / "results" / "tables" / f"main_table_{p}_wilcoxon.csv", index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
