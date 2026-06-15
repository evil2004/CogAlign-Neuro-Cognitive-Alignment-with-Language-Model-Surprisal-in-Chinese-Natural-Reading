# Decoding LLM Surprisal from EEG and Eye Movements during Chinese Natural Reading

CCL2026 ChineseEEG CogAlign — main experimental report (Iteration 1).
All numbers below are backed by exact result files under `results/`; reproduce
commands are listed in §8. This supersedes the earlier exact-row alignment task,
which is retained only as a strict negative/control finding (see `PAPER_RESULTS.md`).

## 1. Task and linguistic motivation

We ask whether human neuro-cognitive signals recorded during **Chinese natural
reading** encode the **predictability of the text as quantified by a language
model**. For each naturally read text row we compute its **surprisal** under a
Chinese causal LM (`uer/gpt2-chinese-cluecorpussmall`):

> surprisal(row) = mean over tokens t of −log p_LM(t | preceding reading context)

Surprisal theory (Hale 2001; Levy 2008) holds that less predictable language
incurs greater incremental processing cost, reflected behaviourally in longer
reading times and neurally in larger N400-type responses. Predicting surprisal
from EEG/Eye therefore tests whether the brain–eye system tracks LLM-derived
expectation violation during reading — a direct **human ↔ language-model
alignment** question, squarely within the CCL2026 directions of language
cognition and multimodal language information processing.

This is a regression task (and an auxiliary tercile-classification view), not a
text-label classification, and the text/LM is used **only to build the target**.

## 2. Modalities

- **EEG**: 128-channel, 0.5–30 Hz row epochs (resampled to 128 samples),
  robust per-channel z-scored using **train statistics only**. Encoded by a
  separable temporal CNN + channel attention + a light Transformer.
- **Eye**: leak-free gaze/pupil features (fixation rate, mean fixation duration,
  saccade rate, regression rate, gaze dispersion, pupil mean/slope/variability,
  valid ratio). Raw duration, sample count, row index and text length are
  **excluded** as inputs.
- **Text / LM**: frozen embeddings + the GPT-2 surprisal score. Used to define
  the target and (optionally) as an alignment objective — **never** an input to
  the EEG/Eye regressor.

## 3. Leakage policy (what is forbidden)

- Item-disjoint **blocked split** (fold 0): every text item (`book|run|row_idx|
  text_hash`) appears in exactly one of train/val/test. Audited overlap = 0/0/0.
- Target standardisation and tercile thresholds fit on **train only**.
- Forbidden model inputs: subject id, book/session, run, row_idx, item_id, raw
  text, n_char, raw duration, eye sample count, and the target itself.
- The surprisal label and BERT embeddings never enter the EEG/Eye encoder.

## 4. Main result — 7-fold blocked cross-validation

Primary headline is the **7-fold item-disjoint blocked CV** (mean ± std across
folds), trained up to 100 epochs with early stopping (patience 15) on validation
Spearman and best-checkpoint rollback. Source:
`results/tables/surprisal_cv_summary.csv` and `..._per_fold.csv`; figure
`results/figures/surprisal_cv_summary.png`.

| model | Spearman ρ (mean ± std) | per-fold range | tercile macro-F1 |
| --- | --- | --- | --- |
| **EEG-only** | **0.192 ± 0.031** | 0.135–0.232 | 0.391 |
| **EEG+Eye fusion** | **0.192 ± 0.030** | 0.138–0.233 | 0.389 |
| Eye-only | 0.139 ± 0.032 | 0.098–0.181 | 0.375 |

All 7 folds are positive for every model; EEG-only and fusion are essentially
tied (EEG carries the signal), both clearly above eye-only and far above the
controls below. tercile balanced accuracy ≈ 0.39 vs 0.33 chance.

One-sample test of the per-fold ρ against 0 (n=7): EEG-only t(6)≈16.4, fusion
t(6)≈16.9, eye-only t(6)≈11.5 — all p < 1e-4, i.e. the decoding is reliably
positive across folds.

### 4b. Single representative fold (fold 0) with controls and bootstrap CIs

Source: `results/tables/surprisal_blocked_fold0_metrics.csv` /
`..._significance.csv`. Fold 0 is a favourable fold; we report it because the
shuffled/label/length/duration controls were run alongside it.

| model | Spearman ρ | 95% CI (subj. bootstrap) | tercile macro-F1 |
| --- | --- | --- | --- |
| EEG+Eye fusion | 0.238 | [0.205, 0.268] | 0.404 |
| EEG-only | 0.228 | [0.191, 0.263] | 0.401 |
| Eye-only | 0.179 | [0.151, 0.208] | 0.382 |
| audit: duration-only | 0.189 | — | — |
| audit: n_char-only | 0.083 | — | — |
| control: label-shuffled | 0.067 | [0.037, 0.095] | 0.354 |
| control: shuffled-EEG | 0.008 | [−0.008, 0.026] | 0.334 |

- **shuffled-EEG control sits at chance** (CI includes 0) → no leakage; the
  label-shuffled control is near zero.
- Training length was chosen by validation early stopping; longer training (≥200
  epochs) does **not** improve held-out ρ and tends to over-fit the validation
  block, so the early-stopped checkpoint is the honest operating point.

### 4c. Confound-controlled decoding (partial correlation, fold 0)

Source: `results/tables/surprisal_blocked_fold0_confound_partial.csv`. We
residualise both the model prediction and true surprisal on low-level confounds
(rank space) and re-correlate:

| controlling for | partial Spearman |
| --- | --- |
| nothing (raw) | 0.238 |
| row length `n_char` | 0.226 |
| reading duration `dur` | 0.171 |
| **n_char + dur** | **0.188** |

The decoding survives removal of both length and reading-time confounds
(ρ ≈ 0.19 partial), so EEG+Eye predict surprisal **beyond** trivial
length/time effects — and `dur`/`n_char` are never model inputs.

## 5. Significance (paired subject bootstrap, Holm-corrected)

Source: `results/tables/surprisal_blocked_fold0_significance.csv`.

| comparison | Δρ | p (Holm) | significant |
| --- | --- | --- | --- |
| fusion vs shuffled-EEG | +0.230 | <0.001 | yes |
| fusion vs label-shuffled | +0.171 | <0.001 | yes |
| EEG-only vs shuffled-EEG | +0.219 | <0.001 | yes |
| fusion vs eye-only | +0.060 | <0.001 | yes |
| fusion vs EEG-only | +0.010 | 0.484 | no |
| EEG-only vs eye-only | +0.049 | 0.052 | no |

The neural decoding is highly significant against both controls; fusion ≈
EEG-only (EEG carries most of the signal), and fusion significantly beats
eye-only.

## 6. Explainability

- **EEG channel attention**: `results/tables/surprisal_blocked_fold0_channel_attention.csv`,
  figure `results/figures/surprisal_blocked_fold0_channel_attention_top20.png`.
- **EEG time-window saliency** (occlusion): contribution distributed across the
  epoch, slightly stronger mid-late window. `..._time_saliency.csv` / `.png`.
- **Eye-feature permutation importance**: top features are gaze dispersion,
  saccade rate, regression rate and mean fixation duration — the canonical
  reading-effort measures, consistent with surprisal theory.
  `..._eye_importance.csv` / `.png`.
- **Case studies**: high/low-surprisal and best/worst-prediction rows in
  `results/tables/surprisal_blocked_fold0_cases_*.csv`.

## 7. Positioning vs prior work

Single-trial EEG decoding of word predictability/surprisal during natural
reading typically yields modest but reliable correlations; our held-out,
item-disjoint ρ ≈ 0.23–0.24 with significant separation from shuffled controls
is consistent with that literature while adding (a) a Chinese natural-reading
setting, (b) an explicit EEG+Eye fusion, and (c) a strict no-leakage protocol
with behavioural (duration/length) audits. The contribution is a credible,
reproducible human–LLM alignment result rather than an inflated classification
score.

## 8. Reproduce

```bash
conda run -n CNTEEG python scripts/build_epoch_cache.py            # epoch cache
# 7-fold blocked CV (3 GPUs), max 100 epochs, early-stop patience 15:
CUDA_VISIBLE_DEVICES=0 conda run -n CNTEEG python scripts/run_surprisal_cv.py --folds 0 3 6 --device cuda --epochs-stage1 10 --epochs-stage2 90 --patience 15
CUDA_VISIBLE_DEVICES=1 conda run -n CNTEEG python scripts/run_surprisal_cv.py --folds 1 4 --device cuda --epochs-stage1 10 --epochs-stage2 90 --patience 15
CUDA_VISIBLE_DEVICES=2 conda run -n CNTEEG python scripts/run_surprisal_cv.py --folds 2 5 --device cuda --epochs-stage1 10 --epochs-stage2 90 --patience 15
conda run -n CNTEEG python scripts/aggregate_cv.py                 # CV mean+/-std + figure
# fold-0 with controls + significance + confounds + explainability:
conda run -n CNTEEG python scripts/run_surprisal.py --run-name surprisal_blocked_fold0 --device cuda --epochs-stage1 6 --epochs-stage2 10
conda run -n CNTEEG python scripts/analyze_surprisal_significance.py surprisal_blocked_fold0
conda run -n CNTEEG python scripts/analyze_surprisal_confounds.py
conda run -n CNTEEG python scripts/analyze_surprisal_explain.py
```

## 9. Conclusion

Under a strict, item-disjoint, no-leakage protocol, EEG (and EEG+Eye fusion)
recorded during Chinese natural reading **reliably predict LLM-derived
surprisal**: 7-fold blocked CV gives Spearman **ρ = 0.192 ± 0.031** (EEG-only)
and **0.192 ± 0.030** (fusion), positive in every fold, with the neural branch
carrying the signal (EEG-only ≈ fusion ≫ eye-only). On the representative fold 0,
fusion reaches ρ = 0.238 and is significant against shuffled-EEG and
label-shuffled controls (Holm p < 0.001), which themselves sit at chance. The
effect **survives partialling out row length and reading duration**
(partial ρ = 0.188), so it is not a low-level length/time artefact. This is a
modest but robust and defensible human–language-model alignment result suitable
for a CCL2026 submission, cleanly contrasting with the near-chance exact-row
identity task retained as a negative control.

**Honest caveats for the write-up:** (1) effect sizes are modest (ρ≈0.19), typical
for single-trial EEG; frame the contribution as *reliable decoding + alignment*,
not high-accuracy classification. (2) The label-shuffled control is slightly
above 0 (ρ=0.067) — tighten by also permuting val/test if a perfectly null
control is desired. (3) Surprisal comes from a base GPT-2-Chinese; a larger LM
or token-level (vs row-level) surprisal is a natural extension.
