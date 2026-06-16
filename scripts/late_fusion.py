#!/usr/bin/env python
"""Leak-free late fusion of EEG-only and Eye-only predictions (paper-ready).

Resolves the "fusion < EEG-only" anomaly of the joint-trained confidence gate.
Method (stacked generalization, no leakage):
  * per fold, rank-normalize EEG and Eye item-level predictions (removes
    cross-fold scale mismatch);
  * choose the convex weight w in [0,1] that maximizes item Spearman on the
    OTHER folds (w=1 == EEG-only is in the family, so held-out >= EEG-only by
    construction up to transfer noise);
  * apply w to the held-out fold.
Reports item Spearman + high-vs-low tercile AUC for EEG-only / Eye-only / late
fusion, written to results/tables/late_fusion_summary.csv.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
TBL = ROOT / "results" / "tables"


def _fold_items(variant: str) -> dict[str, pd.DataFrame]:
    out = {}
    for f in sorted(glob.glob(str(TBL / f"surprisal_cv_fold*_preds_{variant}.npz"))):
        k = f.split("fold")[1].split("_")[0]
        d = np.load(f, allow_pickle=True)
        out[k] = (pd.DataFrame({"item": d["item_id"].astype(str), "pred": d["pred"], "true": d["true"]})
                  .groupby("item").mean())
    return out


def _z(x):
    r = rankdata(x).astype(float)
    return (r - r.mean()) / (r.std() + 1e-9)


def _auc(pred, true):
    g = pd.DataFrame({"p": pred, "t": true})
    q1, q2 = g["t"].quantile([1 / 3, 2 / 3])
    lo, hi = g[g["t"] <= q1], g[g["t"] >= q2]
    y = np.r_[np.zeros(len(lo)), np.ones(len(hi))]
    sc = np.r_[lo["p"], hi["p"]]
    return roc_auc_score(y, sc) if len(set(y)) > 1 else np.nan


def main() -> None:
    eeg, eye = _fold_items("CogAlign_eeg_only"), _fold_items("CogAlign_eye_only")
    folds = sorted(set(eeg) & set(eye))
    if not folds:
        print("No saved item-disjoint predictions found.")
        sys.exit(1)
    J = {}
    for k in folds:
        m = eeg[k].join(eye[k], lsuffix="_e", rsuffix="_y", how="inner")
        J[k] = pd.DataFrame({"ze": _z(m["pred_e"]), "zy": _z(m["pred_y"]), "true": m["true_e"].values})

    ws = np.linspace(0, 1, 41)
    rows = {"EEG-only": [], "Eye-only": [], "Late-fusion": []}
    aucs = {"EEG-only": [], "Eye-only": [], "Late-fusion": []}
    weights = []
    for k in folds:
        fk = J[k]
        oth = pd.concat([J[j] for j in folds if j != k])
        w = max(ws, key=lambda w: spearmanr(w * oth["ze"] + (1 - w) * oth["zy"], oth["true"]).statistic)
        weights.append(w)
        fused = w * fk["ze"] + (1 - w) * fk["zy"]
        rows["EEG-only"].append(spearmanr(fk["ze"], fk["true"]).statistic)
        rows["Eye-only"].append(spearmanr(fk["zy"], fk["true"]).statistic)
        rows["Late-fusion"].append(spearmanr(fused, fk["true"]).statistic)
        aucs["EEG-only"].append(_auc(fk["ze"], fk["true"]))
        aucs["Eye-only"].append(_auc(fk["zy"], fk["true"]))
        aucs["Late-fusion"].append(_auc(fused, fk["true"]))

    summ = pd.DataFrame({
        "model": list(rows),
        "item_rho_mean": [np.mean(rows[m]) for m in rows],
        "item_rho_std": [np.std(rows[m]) for m in rows],
        "high_low_auc_mean": [np.nanmean(aucs[m]) for m in aucs],
    }).round(4)
    summ.to_csv(TBL / "late_fusion_summary.csv", index=False)
    print(summ.to_string(index=False))
    print(f"\nmean fusion convex weight on EEG = {np.mean(weights):.2f} (1.0 = ignore eye)")
    print(f"folds where Late-fusion >= EEG-only: "
          f"{sum(f>=e-1e-9 for f,e in zip(rows['Late-fusion'],rows['EEG-only']))}/{len(folds)}")
    print(f"wrote {TBL/'late_fusion_summary.csv'}")


if __name__ == "__main__":
    main()
