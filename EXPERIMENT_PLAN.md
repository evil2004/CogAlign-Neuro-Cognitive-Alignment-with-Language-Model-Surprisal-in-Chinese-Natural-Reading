# CCL2026 CogAlign Experiment Plan

## 1. Task Definition

Main task T1 is EEG/Eye-to-Text alignment in Chinese natural reading. For each ROWS-ROWE reading segment, the model receives EEG and eye features from the participant and a candidate BERT text representation. It predicts whether the candidate text is the actual row being read and is also evaluated as retrieval over hard candidate pools.

Auxiliary task T2 is semantic integration load decoding. `semantic_shift` is computed from the current row BERT vector against the previous three row vectors. Training-set terciles define low/mid/high load. Only EEG/Eye encoders predict this label; text is not used as input for this auxiliary classifier.

Analysis task T3 compares learned neuro-cognitive representations with BERT semantic shift, EEG channel/time attention, and eye-movement load indicators.

## 2. Modalities

- EEG: fixed-length 128-channel row epochs from filtered 0.5-30 Hz derivatives. Each row is robust z-scored per channel. The model uses temporal separable CNN, channel attention, and a lightweight Transformer.
- Eye: parsed from Tobii G3 `gazedata.gz` inside each `.rar`. Features include fixation rate, mean fixation duration, saccade rate, regression rate, gaze dispersion, pupil mean/slope/variability, and valid ratio.
- Text/BERT: provided BERT-base-Chinese row embeddings are frozen. A trainable projection maps them to the shared alignment space.

## 3. Model

`CogAlign = EEG encoder + Eye encoder + frozen Text/BERT projection + confidence-gated fusion + pair scorer`.

Training is two-stage:

1. Stage 1: contrastive EEG/Text, Eye/Text, and Fused/Text pretraining.
2. Stage 2: fixed hard-negative pair scoring plus semantic-load auxiliary learning.

The loss is:

`InfoNCE(EEG,Text) + InfoNCE(Eye,Text) + InfoNCE(Fused,Text) + BCE(pair) + CE(cogload) + subject-adversarial CE`.

Subject adversarial training discourages subject identity encoding without passing subject id as a predictive input.

## 4. Splits

Main protocol is item-disjoint blocked CV:

- `item_id = book|run|row_idx|text`.
- Each book is sorted by `(run,row_idx)` and divided into 7 contiguous blocks.
- Fold `k`: test block `k`, validation block `k+1`, all remaining blocks train.
- The same text item across all subjects cannot cross train/validation/test.

Additional protocols:

- LOSO: leave one subject as test, one other subject as validation.
- Dual-heldout: test uses one held-out subject and one held-out item block; training excludes both the test subject and test block.

## 5. Leakage Controls

Forbidden model inputs:

`subject`, `book/session`, `run`, `row_idx`, `item_id`, raw text, `n_char`, raw reading duration, and eye sample count.

Hard negatives:

- same split;
- same book;
- exact same character length;
- different `item_id`.

Controls reported:

- constant chance;
- length-gap control, expected at chance because exact-length negatives make `n_char_gap=0` for positive and negative pairs;
- EEG-only shared encoder;
- Eye-only shared encoder;
- EEG handcrafted ridge retrieval baseline.

## 6. Metrics

Primary pairwise metrics:

- macro-F1;
- balanced accuracy;
- ROC-AUC;
- PR-AUC.

Retrieval metrics:

- Top-1;
- Top-5;
- MRR;
- requested and effective candidate-pool size.

Statistics:

- subject bootstrap confidence interval for macro-F1;
- paired Wilcoxon comparison of fused vs EEG-only and Eye-only branches.

## 7. Outputs

All new outputs stay in `CCL2026_ChineseEEG_CogAlign/`:

- source code under `src/cogalign/`;
- scripts under `scripts/`;
- configs under `configs/`;
- generated eye and epoch caches under `data_cache/`;
- CSV results under `results/tables/`;
- logs under `results/logs/`;
- figures under `results/figures/`;
- checkpoints under `results/models/`;
- generated summary in `PAPER_RESULTS.md`.
