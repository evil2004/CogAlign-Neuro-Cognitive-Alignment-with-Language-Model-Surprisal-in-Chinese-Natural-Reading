#!/usr/bin/env python
"""Build token-level table: per-character surprisal + proportional onset.
Separate branch; writes to results_token/. Does NOT touch row-level outputs."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"scripts"))
from cogalign.config import ExperimentConfig
from cogalign.events import pair_rows_rowe, preproc_events_path
from build_epoch_cache import text_rows, list_runs
from cogalign_token.token_surprisal import TokenSurprisalLM

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="+", default=list(ExperimentConfig().subjects))
    ap.add_argument("--books", nargs="+", default=list(ExperimentConfig().books))
    ap.add_argument("--data-root", default="/data/my/ds004952")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(ROOT/"results_token"/"tables"/"token_table.csv"))
    args = ap.parse_args()
    root = Path(args.data_root)
    lm = TokenSurprisalLM(device=args.device)
    rows = []
    for book in args.books:
        for run in sorted(set(r for s in args.subjects for r in list_runs(root, s, book))):
            txts = text_rows(root, book, run)
            if not txts: continue
            # per-run reading context resets; surprisal depends only on text+context, same across subjects
            ctx = []
            row_tokens = {}  # row_idx -> token list
            for ri, tx in enumerate(txts):
                toks, ctx = lm.row_token_surprisal(tx, ctx)
                row_tokens[ri] = (tx, toks)
            for subj in args.subjects:
                ev_path = preproc_events_path(root, subj, book, run)
                if not ev_path.exists(): continue
                pairs = pair_rows_rowe(pd.read_csv(ev_path, sep="\t", encoding="utf-8-sig"))
                for _, pr in pairs.iterrows():
                    ri = int(pr["row_idx"]); s=float(pr["start"]); e=float(pr["end"]); dur=e-s
                    if ri not in row_tokens: continue
                    tx, toks = row_tokens[ri]; L=max(len(tx),1)
                    item_id = f"{book}|run-{run:02d}|row-{ri:04d}|{tx}"
                    for k,t in enumerate(toks):
                        mid = (t["char_start"]+t["char_end"])/2.0
                        onset = s + (mid/L)*dur
                        rows.append({"subject":subj,"book":book,"run":run,"row_idx":ri,
                            "item_id":item_id,"tok_idx":k,"char_pos":mid,"tok":t["tok"],
                            "surprisal":t["surprisal"],"onset":onset,"row_start":s,"row_end":e})
            print(f"[token] {book} run-{run}: rows={len(txts)} cum_tokens={len(rows)}", flush=True)
    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"[token] wrote {len(df)} tokens -> {args.out}")
    print(df.head(8).to_string(index=False))
    print("surprisal stats:", df["surprisal"].describe().round(3).to_dict())

if __name__ == "__main__":
    main()
