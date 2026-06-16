#!/usr/bin/env python
"""Build (and cache) multi-layer LM features for the CogAlign v2 LM encoder.

Split-agnostic, text-derived (audit item D): computed per unique
(book, run, row_idx) over reading-order context, with no subject/EEG info. Run
once with the CNTEEG env (transformers + offline GPT-2-chinese cache).

Usage:
  build_lm_features_cache.py --device cuda
  build_lm_features_cache.py --device cuda --limit-rows 50   # smoke
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cogalign.config import ExperimentConfig, Paths  # noqa: E402
from cogalign.data import load_epoch_arrays  # noqa: E402
from cogalign.lm_features import compute_lm_features  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--context-tokens", type=int, default=192)
    ap.add_argument("--limit-rows", type=int, default=None, help="Smoke: cap unique rows.")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = ExperimentConfig(paths=Paths(project_root=ROOT))
    _, _, meta = load_epoch_arrays(cfg)
    if args.limit_rows is not None:
        uniq = meta.drop_duplicates(["book", "run", "row_idx"]).head(args.limit_rows)
        meta = meta.merge(uniq[["book", "run", "row_idx"]], on=["book", "run", "row_idx"])
    res = compute_lm_features(
        meta, cache_dir=cfg.paths.cache_dir, context_tokens=args.context_tokens,
        device=args.device, overwrite=args.overwrite,
    )
    print(f"[lm-features] rows={len(res.keys)} n_layers={res.n_layers} "
          f"hidden_dim={res.hidden_dim} model={res.model_name}")
    import numpy as np
    print(f"[lm-features] finite layer_feats={np.isfinite(res.layer_feats).mean():.3f} "
          f"entropy[min,med,max]=[{np.nanmin(res.entropy):.2f},"
          f"{np.nanmedian(res.entropy):.2f},{np.nanmax(res.entropy):.2f}]")


if __name__ == "__main__":
    main()
