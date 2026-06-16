# CCL2026 ChineseEEG CogAlign

Lean reproducible package for the ChineseEEG row-level surprisal alignment
experiments. The cleaned directory keeps the data caches, model code, trained
fold-0 checkpoint, canonical result tables, and scripts needed to reproduce the
paper numbers and figures.

## Kept Layout

- `src/`: CogAlign model, data loading, splits, labels, metrics, surprisal, and LM feature utilities.
- `scripts/`: only the reproduction and analysis entry points.
- `data_cache/`: reusable EEG, eye, surprisal, fixation, and GPT-2 layer caches.
- `results/`: canonical row-level tables, figures, audits, and trained checkpoint.
- `results_token/`: token/fixation/ERP negative-control summaries and cached token EEG features.

Raw ChineseEEG data are expected at `/data/my/ds004952`. Cached epoch files live
under `data_cache/epochs/`; if they are missing, rebuild them with:

```bash
python scripts/build_epoch_cache.py
```

## Main Reproduction

Run the 7-fold item-disjoint surprisal decoding:

```bash
python scripts/run_surprisal_cv.py \
  --folds 0 1 2 3 4 5 6 --device cuda
python scripts/analyze_surprisal_full.py
python scripts/late_fusion.py
```

Run fold-0 controls and analyses:

```bash
python scripts/run_surprisal.py --device cuda
python scripts/analyze_surprisal_significance.py
python scripts/analyze_surprisal_confounds.py
python scripts/analyze_surprisal_explain.py
python scripts/analyze_layer_alignment.py
```

Run subject+item held-out and aggregate:

```bash
python scripts/run_subject_disjoint_cv.py \
  --protocol dual --device cuda
python scripts/aggregate_main_table.py --protocol dual
```

Regenerate figures:

```bash
python scripts/make_figures_v2.py
```

Token/fixation controls are under `scripts/token_branch/` plus
`scripts/run_fixation_decode.py` and `scripts/run_item_erp_decode.py`.

## Canonical Outputs

- `results/tables/surprisal_cv_full_summary.csv`
- `results/tables/late_fusion_summary.csv`
- `results/tables/main_table_dual.csv`
- `results/tables/surprisal_blocked_fold0_*.csv`
- `results/tables/full_blocked_fold0_e520_es_{metrics,retrieval}.csv`
- `results/figures/fig_*.png`
- `results/models/surprisal_blocked_fold0_fusion.pt`

Leakage rule: the trained heads receive EEG epochs and leak-controlled eye
features only. Subject/book/run/row index/item id/text/text length/raw duration,
LM features, and target values are never positive model inputs.
