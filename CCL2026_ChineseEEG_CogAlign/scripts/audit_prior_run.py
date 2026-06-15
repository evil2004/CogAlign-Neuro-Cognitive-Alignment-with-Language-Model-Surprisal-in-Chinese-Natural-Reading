#!/usr/bin/env python
"""Audit the prior strict-run result files (Phase 1, task 2.1).

This script programmatically loads and parses the existing strict-run result
files for the ``full_blocked_fold0_e520_es`` run and emits a normalized audit
summary. It is intentionally read-only with respect to existing result files:
it only creates *new* output files (``prior_run_audit_summary.csv`` and
``prior_run_audit_summary.json``).

What it verifies / records:
  * Leakage audit: item overlaps train/val/test are all 0 (item-disjoint).
  * Fused exact-row alignment metrics on the test split are near chance.
  * Retrieval metrics (Top-1/Top-5/MRR per pool size) on the test split.
  * Significance tests (if the significance CSV is present): fused vs EEG-only
    and fused vs Eye-only are not significant.

Usage:
    python scripts/audit_prior_run.py
    python scripts/audit_prior_run.py --run-name full_blocked_fold0_e520_es

All paths default to the standard layout under ``CCL2026_ChineseEEG_CogAlign/``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# A two-class identity-alignment task: chance ROC-AUC / PR-AUC / balanced
# accuracy = 0.5. "Near chance" means the test metric sits within this band of
# 0.5. The band is generous enough to absorb sampling noise yet tight enough to
# distinguish a genuine signal.
CHANCE_LEVEL = 0.5
NEAR_CHANCE_BAND = 0.02
SIGNIFICANCE_ALPHA = 0.05


def _load_csv(path: Path, label: str, missing: list[str]) -> pd.DataFrame | None:
    if not path.exists():
        missing.append(f"{label}: {path}")
        return None
    return pd.read_csv(path)


def _load_json(path: Path, label: str, missing: list[str]) -> dict | None:
    if not path.exists():
        missing.append(f"{label}: {path}")
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def audit_leakage(audit: dict | None) -> dict:
    """Normalize the leakage-audit JSON and check item-disjointness."""
    if audit is None:
        return {"available": False}
    overlaps = {
        "train_val": audit.get("item_overlap_train_val"),
        "train_test": audit.get("item_overlap_train_test"),
        "val_test": audit.get("item_overlap_val_test"),
    }
    item_disjoint = all(v == 0 for v in overlaps.values())
    return {
        "available": True,
        "n_samples": audit.get("n_samples"),
        "split_counts": audit.get("split_counts"),
        "unique_items_by_split": audit.get("unique_items_by_split"),
        "item_overlaps": overlaps,
        "item_disjoint": item_disjoint,
    }


def audit_fused_metrics(metrics: pd.DataFrame | None) -> dict:
    """Extract the fused test-split metrics and judge near-chance status."""
    if metrics is None:
        return {"available": False}
    test = metrics[metrics["split"] == "test"]
    fused = test[test["model"] == "CogAlign_fused"]
    if fused.empty:
        return {"available": True, "fused_row_found": False}
    row = fused.iloc[0]
    macro_f1 = float(row["macro_f1"])
    balanced_accuracy = float(row["balanced_accuracy"])
    roc_auc = float(row["roc_auc"])
    pr_auc = float(row["pr_auc"])
    # Judge near-chance on the discrimination metrics (balanced acc / ROC / PR),
    # all of which have a chance level of 0.5.
    near_chance = all(
        abs(v - CHANCE_LEVEL) <= NEAR_CHANCE_BAND
        for v in (balanced_accuracy, roc_auc, pr_auc)
    )

    def _metric_for(model: str, col: str) -> float | None:
        sub = test[test["model"] == model]
        return float(sub.iloc[0][col]) if not sub.empty else None

    return {
        "available": True,
        "fused_row_found": True,
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_accuracy,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "macro_f1_ci_low": (
            float(row["macro_f1_ci_low"]) if pd.notna(row.get("macro_f1_ci_low")) else None
        ),
        "macro_f1_ci_high": (
            float(row["macro_f1_ci_high"]) if pd.notna(row.get("macro_f1_ci_high")) else None
        ),
        "eeg_only_roc_auc": _metric_for("EEG_only_shared", "roc_auc"),
        "eye_only_roc_auc": _metric_for("Eye_only_shared", "roc_auc"),
        "chance_level": CHANCE_LEVEL,
        "near_chance_band": NEAR_CHANCE_BAND,
        "fused_near_chance": near_chance,
    }


def audit_retrieval(retrieval: pd.DataFrame | None) -> dict:
    """Normalize retrieval metrics for the fused model on the test split."""
    if retrieval is None:
        return {"available": False}
    test = retrieval[retrieval["split"] == "test"]
    pools = []
    for _, row in test.sort_values("pool_size").iterrows():
        pools.append(
            {
                "pool_size": int(row["pool_size"]),
                "top1": float(row["top1"]),
                "top5": float(row["top5"]),
                "mrr": float(row["mrr"]),
                "n_queries": int(row["n_queries"]) if pd.notna(row.get("n_queries")) else None,
            }
        )
    return {"available": True, "pools": pools}


def audit_significance(sig: pd.DataFrame | None) -> dict:
    """Normalize significance tests; flag whether fused beats EEG/Eye."""
    if sig is None:
        return {"available": False}
    comparisons = []
    any_significant = False
    for _, row in sig.iterrows():
        p_value = float(row["p_value"])
        delta = float(row["mean_accuracy_delta"])
        significant = p_value < SIGNIFICANCE_ALPHA
        fused_better = significant and delta > 0
        any_significant = any_significant or fused_better
        comparisons.append(
            {
                "comparison": str(row["comparison"]),
                "mean_accuracy_delta": delta,
                "p_value": p_value,
                "significant_at_0.05": significant,
                "fused_significantly_better": fused_better,
            }
        )
    return {
        "available": True,
        "alpha": SIGNIFICANCE_ALPHA,
        "comparisons": comparisons,
        "fused_significantly_beats_any_branch": any_significant,
    }


def build_summary(run_name: str, leakage: dict, fused: dict, retrieval: dict, significance: dict) -> dict:
    overall_near_chance = bool(fused.get("fused_near_chance")) and not significance.get(
        "fused_significantly_beats_any_branch", False
    )
    return {
        "run_name": run_name,
        "task": "exact_row_eeg_eye_to_text_identity_alignment",
        "task_role": "negative_control",
        "leakage_audit": leakage,
        "fused_metrics": fused,
        "retrieval": retrieval,
        "significance": significance,
        "verdict": {
            "item_disjoint": leakage.get("item_disjoint"),
            "fused_near_chance": fused.get("fused_near_chance"),
            "fused_significantly_beats_any_branch": significance.get(
                "fused_significantly_beats_any_branch"
            ),
            "overall_negative_control": overall_near_chance,
        },
    }


def summary_to_rows(summary: dict) -> list[dict]:
    """Flatten the nested summary into tidy metric rows for a CSV."""
    rows: list[dict] = []
    rn = summary["run_name"]

    leak = summary["leakage_audit"]
    if leak.get("available"):
        rows.append({"run_name": rn, "section": "leakage", "metric": "n_samples", "value": leak["n_samples"]})
        for split, count in (leak.get("split_counts") or {}).items():
            rows.append({"run_name": rn, "section": "leakage", "metric": f"split_count_{split}", "value": count})
        for split, count in (leak.get("unique_items_by_split") or {}).items():
            rows.append({"run_name": rn, "section": "leakage", "metric": f"unique_items_{split}", "value": count})
        for pair, val in (leak.get("item_overlaps") or {}).items():
            rows.append({"run_name": rn, "section": "leakage", "metric": f"item_overlap_{pair}", "value": val})
        rows.append({"run_name": rn, "section": "leakage", "metric": "item_disjoint", "value": leak["item_disjoint"]})

    fused = summary["fused_metrics"]
    if fused.get("available") and fused.get("fused_row_found"):
        for metric in ("macro_f1", "balanced_accuracy", "roc_auc", "pr_auc",
                       "macro_f1_ci_low", "macro_f1_ci_high",
                       "eeg_only_roc_auc", "eye_only_roc_auc", "fused_near_chance"):
            rows.append({"run_name": rn, "section": "fused_metrics", "metric": metric, "value": fused.get(metric)})

    retr = summary["retrieval"]
    if retr.get("available"):
        for pool in retr["pools"]:
            ps = pool["pool_size"]
            for metric in ("top1", "top5", "mrr"):
                rows.append({"run_name": rn, "section": "retrieval", "metric": f"pool{ps}_{metric}", "value": pool[metric]})

    sig = summary["significance"]
    if sig.get("available"):
        for comp in sig["comparisons"]:
            name = comp["comparison"]
            rows.append({"run_name": rn, "section": "significance", "metric": f"{name}_delta", "value": comp["mean_accuracy_delta"]})
            rows.append({"run_name": rn, "section": "significance", "metric": f"{name}_p_value", "value": comp["p_value"]})
            rows.append({"run_name": rn, "section": "significance", "metric": f"{name}_significant", "value": comp["significant_at_0.05"]})

    verdict = summary["verdict"]
    for metric, value in verdict.items():
        rows.append({"run_name": rn, "section": "verdict", "metric": metric, "value": value})
    return rows


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Audit prior strict-run result files (Phase 1).")
    ap.add_argument("--run-name", default="full_blocked_fold0_e520_es")
    ap.add_argument("--tables-dir", default=str(ROOT / "results" / "tables"))
    ap.add_argument("--logs-dir", default=str(ROOT / "results" / "logs"))
    ap.add_argument("--out-prefix", default="prior_run_audit_summary",
                    help="Output filename prefix written under the tables dir.")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    tables_dir = Path(args.tables_dir)
    logs_dir = Path(args.logs_dir)
    run = args.run_name

    missing: list[str] = []
    metrics = _load_csv(tables_dir / f"{run}_metrics.csv", "metrics", missing)
    retrieval = _load_csv(tables_dir / f"{run}_retrieval.csv", "retrieval", missing)
    audit_json = _load_json(logs_dir / f"{run}_leakage_audit.json", "leakage_audit", missing)
    # Significance is optional context for task 2.2; absence is not fatal.
    significance = _load_csv(tables_dir / f"{run}_significance.csv", "significance", missing)

    if missing:
        print("WARNING: the following referenced result files were not found:", file=sys.stderr)
        for item in missing:
            print(f"  - {item}", file=sys.stderr)

    summary = build_summary(
        run_name=run,
        leakage=audit_leakage(audit_json),
        fused=audit_fused_metrics(metrics),
        retrieval=audit_retrieval(retrieval),
        significance=audit_significance(significance),
    )

    out_json = tables_dir / f"{args.out_prefix}.json"
    out_csv = tables_dir / f"{args.out_prefix}.csv"
    tables_dir.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    pd.DataFrame(summary_to_rows(summary)).to_csv(out_csv, index=False)

    # Human-readable console report.
    leak = summary["leakage_audit"]
    fused = summary["fused_metrics"]
    verdict = summary["verdict"]
    print("=" * 72)
    print(f"Prior-run audit: {run}")
    print("=" * 72)
    if leak.get("available"):
        print(f"  item overlaps (train/val, train/test, val/test): "
              f"{leak['item_overlaps']['train_val']}/"
              f"{leak['item_overlaps']['train_test']}/"
              f"{leak['item_overlaps']['val_test']}  "
              f"=> item_disjoint={leak['item_disjoint']}")
    if fused.get("fused_row_found"):
        print(f"  fused test macro-F1={fused['macro_f1']:.4f}  "
              f"balanced_acc={fused['balanced_accuracy']:.4f}  "
              f"ROC-AUC={fused['roc_auc']:.4f}  PR-AUC={fused['pr_auc']:.4f}")
        print(f"  fused near chance (band +/-{fused['near_chance_band']} around "
              f"{fused['chance_level']}): {fused['fused_near_chance']}")
    print(f"  VERDICT overall_negative_control={verdict['overall_negative_control']}")
    print(f"  wrote: {out_csv}")
    print(f"  wrote: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
