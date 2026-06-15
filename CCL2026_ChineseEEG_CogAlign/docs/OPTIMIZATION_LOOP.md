# CCL2026 CogAlign — Optimization Loop (toward a submission-grade result)

Baseline (Iteration 1, surprisal regression, item-disjoint blocked fold-0, single-trial cross-subject):
- EEG-only Spearman ρ = 0.228 [0.191, 0.263]; Eye-only 0.179; **Fusion 0.238 [0.205, 0.268]**.
- Controls clean: shuffled-EEG ρ = 0.008 (CI incl. 0); label-shuffled 0.067; duration-audit 0.189; n_char-audit 0.083.
- Holm-significant: fusion/EEG ≫ shuffled & label controls; fusion > eye-only.

ρ≈0.24 single-trial cross-subject is the *hardest* framing. The loop below raises it with
**no leakage / no cheating**. Each iteration: change → run → compare to controls → keep only if
held-out ρ improves AND controls stay at chance → log here.

## Guardrails (invariant across all iterations)
- Item-disjoint blocked splits; train-only fitting of thresholds/scalers/surprisal-standardization.
- Surprisal, n_char, duration, ids, raw text/BERT are NEVER model inputs.
- Every iteration re-runs shuffled-EEG + label-shuffled controls; they must stay ~0.
- Report bootstrap CIs + Holm-corrected paired tests.

## Iteration A — Evaluation framing (no retrain)
- A1 within-subject ρ (per-subject then average). RESULT: fusion 0.240 ≈ pooled → model already
  generalizes across subjects (good); not the lever.
- A2 **item-level trial-averaging** (avg predictions across the ~10 readers of each item). Surprisal is a
  per-item property; averaging denoises (ERP SNR gain). Expected large, legitimate gain. [running]

## Iteration B — Target + protocol quality
- B1 Stronger Chinese LLM surprisal (e.g. larger GPT-2 / Qwen) for a cleaner target.
- B2 Add word-length & frequency covariates; report **partial** correlation (EEG beyond length/freq).
- B3 5-fold blocked CV → mean ± 95% CI (fold-0 only so far).

## Iteration C — EEG signal (biggest scientific lever)
- C1 Replace fixed-128-resample epoching with **native-time epochs** (real sfreq, fixed window),
  preserving temporal + spectral structure.
- C2 **Fixation-locked FRP epochs** (co-registered EEG–eye); add theta/alpha/beta band-power features.
- C3 Stronger EEG encoder (spatial filtering, deeper temporal conv / more transformer layers, LR schedule).

## Iteration D — Contribution framing (novelty for CCL)
- D1 EEG↔LLM **representational alignment** (RSA / linear-CKA across LLM layers) as a second result.
- D2 Interpretability: channel topography, time-window saliency, fixation-locked FRP, qualitative cases.
- D3 Frame as "human neural reading effort aligns with LLM surprisal / representations".

## Results log
| iter | change | fusion ρ (test) | control shuffled-EEG | notes |
|------|--------|-----------------|----------------------|-------|
| 1 | surprisal single-trial | 0.238 | 0.008 | baseline |
| A1 | within-subject avg | 0.240 | — | ≈ pooled; model generalizes across subjects |
| A2 | item trial-averaged | 0.318 (Pearson 0.341) | — | 1575 items, ~8.8 readers; per-item denoise |
