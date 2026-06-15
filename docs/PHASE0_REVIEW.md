# Phase 0 Review — CCL2026 ChineseEEG CogAlign Next

This document summarizes the reference docs and current strict-run result tables/logs
reviewed before any new coding (spec task 1.2, _Requirements: 1.4_). Sources reviewed:
`EXPERIMENT_PLAN.md`, `LEAKAGE_POLICY.md`, `PAPER_RESULTS.md`, `README.md`, and the strict
run `full_blocked_fold0_e520_es` tables/logs under `results/`. Legacy
`backup_old_experiments/` was intentionally **not** read.

## 1. Dataset Paths

- Dataset: **ChineseEEG / OpenNeuro `ds004952`**, local path **`/data/my/ds004952`**.
- EEG: row-level ROWS–ROWE epochs, **128 channels**, fixed **128 time samples**, filtered
  0.5–30 Hz derivatives, robust per-channel z-score (train statistics only).
- Eye: Tobii G3 `.rar` recordings from `derivatives/eyetracking_data`, parsed from
  `gazedata.gz`, cached under `data_cache/eye_runs/` (231 per-run CSVs present).
- Text: displayed Chinese text rows plus precomputed **frozen BERT-base-Chinese** row
  embeddings.
- Sample unit: one naturally read text row for one subject.
- Epoch cache lookup order: `data_cache/epochs/` first; fallback to backed-up
  `_archive_legacy/NeuroSem_CH/data_cache`.

## 2. Existing CogAlign Architecture

`CogAlign = EEG encoder + Eye encoder + frozen Text/BERT projection + confidence-gated
fusion + pair scorer`.

- **EEG encoder:** temporal separable CNN + channel attention + lightweight Transformer
  over 128ch × time epochs; exposes a `channel_attention` map for explainability.
- **Eye encoder:** leak-free gaze/pupil features — fixation rate, mean fixation duration,
  saccade rate, regression rate, gaze dispersion, pupil mean/slope/variability, valid ratio.
- **Text/BERT projection:** frozen BERT row embeddings, trainable lightweight projection to
  shared alignment space (never fine-tuned, never a direct classifier input).
- **Confidence-gated fusion:** combines EEG + Eye embeddings into a fused embedding.
- **Pair scorer:** exact-row EEG/Eye-vs-text pair scoring (control/negative task).
- **Two-stage training:** Stage 1 contrastive EEG/Text, Eye/Text, Fused/Text pretraining;
  Stage 2 fixed hard-negative pair scoring + semantic-load auxiliary.
- **Combined loss:** `InfoNCE(EEG,Text) + InfoNCE(Eye,Text) + InfoNCE(Fused,Text) +
  BCE(pair) + CE(cogload) + subject-adversarial CE`. Subject id is an adversarial nuisance
  target only, never a positive predictive input.

## 3. Strict Exact-Row Alignment Result (Negative / Control Finding)

Run: **`full_blocked_fold0_e520_es`**, protocol item-disjoint blocked CV, fold 0.

Leakage audit (`results/logs/full_blocked_fold0_e520_es_leakage_audit.json`):
- Samples: **102500** — train **73850**, val **14791**, test **13859**.
- Unique items: train 7882, val 1577, test 1578.
- Item overlaps train/val, train/test, val/test: **0 / 0 / 0** (fully item-disjoint).

Main pairwise results (test split, `results/tables/full_blocked_fold0_e520_es_metrics.csv`):

| model | macro-F1 | balanced acc | ROC-AUC | PR-AUC | macro-F1 95% CI |
| --- | --- | --- | --- | --- | --- |
| **CogAlign_fused** | **0.4997** | 0.5037 | **0.5065** | 0.5043 | [0.4957, 0.5024] |
| EEG_only_shared | 0.5030 | 0.5045 | 0.5038 | 0.5029 | [0.4993, 0.5061] |
| Eye_only_shared | 0.5127 | 0.5127 | 0.5163 | 0.5103 | [0.5067, 0.5161] |
| constant_chance | 0.3333 | 0.5000 | 0.5000 | 0.5000 | — |
| length_gap_control | 0.3333 | 0.5000 | 0.5000 | 0.5000 | — |

Retrieval (test, `results/tables/full_blocked_fold0_e520_es_retrieval.csv`):

| pool | Top-1 | Top-5 | MRR |
| --- | --- | --- | --- |
| 10 | **0.1056** | 0.5056 | 0.2983 |
| 50 | 0.0277 | 0.1063 | 0.0968 |
| 100 | 0.0189 | 0.0567 | 0.0598 |

Significance (`results/tables/full_blocked_fold0_e520_es_significance.csv`):
- fused vs EEG-only: Δacc −0.0035, p = 0.383 (not significant).
- fused vs Eye-only: Δacc −0.0092, p = 0.082 (not significant).

**Conclusion:** under strict item-disjoint, no-leakage, exact-length hard-negative
evaluation, exact-row EEG/Eye-to-Text identity alignment is **near chance** (fused macro-F1
0.4997, ROC-AUC 0.5065, retrieval Top-1@10 0.1056). The fused model does **not** beat
EEG-only or Eye-only branches. This result MUST be reported only as a strict negative /
control finding, never as the CCL2026 main contribution. The next phase pivots the main task
to context-driven semantic integration / reading-load prediction and representation
alignment.

## 4. Leakage-Policy Constraints

- Blocked protocol groups **all** subject repetitions of the same `item_id` into a single
  split; leakage-audit JSON must show **zero** train/val/test item overlap.
- `item_id = book|run|row_idx|text_hash` — deterministic and unique per textual row.
- Each book sorted by `(run, row_idx)`, split into 7 contiguous reading-order blocks; fold
  `k`: test block `k`, val block `k+1`, remaining blocks train.
- **Train-only fitting:** semantic-load tercile thresholds, normalizers/scalers, early
  stopping, hard negatives and hyperparameters use train/validation only — never test.
- **Hard negatives:** same split, same book, **exact same character length**, different
  `item_id`; samples lacking such a candidate are dropped (not relaxed). Exact-length
  matching forces `n_char_gap = 0`, so the length-only control sits at chance by construction.
- Text/BERT vectors are used only for label construction, alignment loss, candidate controls
  or qualitative analysis — never as direct input to the evaluated EEG/Eye classifier.
- Supplementary protocols: LOSO and dual-heldout (held-out subject + held-out item block).
- Verdict rule: results whose CI overlaps the chance band are reported as
  negative/inconclusive; a control scoring suspiciously above chance triggers a leakage audit
  before any model result is interpreted.

## 5. Forbidden Model Inputs

Never passed to any encoder/classifier:

- `subject` id
- `book` / `session` id
- `run` id
- `row_idx` (reading-order row index)
- `item_id`
- raw text string
- `n_char` / character count
- raw reading duration
- eye sample count (`n_samples`)
- any label derived from test data

## 6. Output Isolation (Confirmed)

All new artifacts stay under `CCL2026_ChineseEEG_CogAlign/` (code in `src/cogalign/`,
`scripts/`, `configs/`; outputs in `results/{tables,logs,figures,models}`, caches in
`data_cache/`, docs in `docs/`) and `.kiro/specs/ccl2026-cogalign-next/`. Legacy
`TNSA_Net/` and `backup_old_experiments/` are read-only references and are never overwritten,
reused as new evidence, or deleted.
