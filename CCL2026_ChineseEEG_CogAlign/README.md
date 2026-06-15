# CCL2026 ChineseEEG CogAlign

New, independent CCL2026 experiment package for Chinese natural reading EEG/Eye/Text alignment. This directory is intentionally separate from `TNSA_Net/` and `_archive_legacy/`; old code and outputs are backed up under `backup_old_experiments/`.

## Research Target

CogAlign studies whether EEG and eye movements recorded during Chinese natural reading align with the actually read text representation. The topic matches CCL2026 directions on Chinese language processing, language cognition, multimodal language information processing, and alignment between language models and human language processing.

CCL2026 notice: https://cips-cl.org/static/CCL2026/cclEssay/notice/index.html

## Data

- Dataset: ChineseEEG / OpenNeuro ds004952 at `/data/my/ds004952`.
- EEG: row-level ROWS-ROWE epochs, 128 channels, fixed 128 time samples.
- Eye: Tobii G3 `.rar` recordings from `derivatives/eyetracking_data`, parsed from `gazedata.gz`.
- Text: displayed Chinese text rows plus provided BERT-base-Chinese row embeddings.
- Unit: one naturally read text row for one subject.

The training code first looks for new epoch caches under `data_cache/epochs/`. If absent, it falls back to the compatible backed-up epoch cache in `_archive_legacy/NeuroSem_CH/data_cache` so the pipeline can run immediately.

## Run

Smoke experiment with real eye features:

```bash
python CCL2026_ChineseEEG_CogAlign/scripts/run_experiment.py \
  --mode smoke \
  --run-name smoke_cogalign_eye \
  --eye-source rar \
  --subjects sub-04 sub-05 \
  --books LittlePrince GarnettDream \
  --max-items-per-book 70 \
  --max-samples-per-split 128 \
  --epochs-stage1 1 \
  --epochs-stage2 1 \
  --batch-size 16 \
  --bootstrap-iters 10
```

Build a fresh new epoch cache from ds004952 derivatives:

```bash
python CCL2026_ChineseEEG_CogAlign/scripts/build_epoch_cache.py \
  --subjects sub-04 sub-05 \
  --books LittlePrince GarnettDream
```

Full blocked protocol:

```bash
python CCL2026_ChineseEEG_CogAlign/scripts/run_experiment.py \
  --mode full \
  --run-name full_blocked_fold0 \
  --protocol blocked \
  --fold 0 \
  --eye-source rar \
  --device cpu
```

Optional protocols:

```bash
python CCL2026_ChineseEEG_CogAlign/scripts/run_experiment.py --mode full --protocol loso --test-subject sub-15
python CCL2026_ChineseEEG_CogAlign/scripts/run_experiment.py --mode full --protocol dual --fold 0 --test-subject sub-15
```

## Outputs

- `results/tables/*metrics.csv`: macro-F1, balanced accuracy, ROC-AUC, PR-AUC.
- `results/tables/*retrieval.csv`: Top-1/Top-5/MRR retrieval.
- `results/tables/*significance.csv`: paired statistical comparisons.
- `results/logs/*leakage_audit.json`: split and item-overlap audit.
- `results/figures/*.png`: summary figures and interpretability plots.
- `results/models/*.pt`: trained CogAlign checkpoint.
- `PAPER_RESULTS.md`: generated paper-ready summary.

## Leakage Rules

The model never receives `subject`, `book`, `run`, `row_idx`, `item_id`, `text`, `n_char`, raw duration, or eye sample count as inputs. Pairwise hard negatives are sampled from the same split, same book, and exactly the same character length. Blocked splits keep all subject repetitions of a text item in only one of train/validation/test.
