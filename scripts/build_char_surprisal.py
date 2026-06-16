#!/usr/bin/env python
"""TOKEN BRANCH: per-character surprisal from GPT-2-Chinese, aligned to char_idx.
For each row, treat each Chinese character as one token (char-based vocab),
condition on preceding chars within the run (sliding window), compute
-log p(char_i | context). Cache: data_cache/char_surprisal_{book}.csv
columns: book,run,row_idx,char_idx,char,char_surprisal
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
MODEL="uer/gpt2-chinese-cluecorpussmall"; CTX=192

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--books",nargs="+",default=["LittlePrince"])
    ap.add_argument("--device",default="cuda"); a=ap.parse_args()
    from transformers import BertTokenizerFast, AutoModelForCausalLM
    tok=BertTokenizerFast.from_pretrained(MODEL); lm=AutoModelForCausalLM.from_pretrained(MODEL).eval().to(a.device)
    for book in a.books:
        # gather unique rows from any epoch cache meta (text identical across subjects)
        rows={}
        for npz in (ROOT/"data_cache"/"epochs").glob(f"epochs_*_{book}_0.5_30.npz"):
            meta=pd.DataFrame(np.load(npz,allow_pickle=True)["meta"])
            for r in meta.itertuples():
                rows[(int(r.run),int(r.row_idx))]=str(r.text)
        recs=[]
        # group by run, keep reading order context
        for run in sorted({k[0] for k in rows}):
            ctx_ids=[]
            for ri in sorted([k[1] for k in rows if k[0]==run]):
                txt=rows[(run,ri)].strip()
                if not txt: continue
                char_ids=[tok.convert_tokens_to_ids(c) for c in txt]
                char_ids=[i if i is not None and i>0 else tok.unk_token_id for i in char_ids]
                window=ctx_ids[-CTX:] or [tok.cls_token_id]
                inp=window+char_ids; n=len(char_ids)
                with torch.no_grad():
                    ids=torch.tensor([inp],device=a.device)
                    lp=torch.log_softmax(lm(ids).logits[0].float(),dim=-1)
                    for k in range(n):
                        pos=len(inp)-n+k
                        s=-lp[pos-1,inp[pos]].item()
                        recs.append(dict(book=book,run=run,row_idx=ri,char_idx=k,char=txt[k],char_surprisal=float(s)))
                ctx_ids.extend(char_ids)
            print(f"{book} run{run}: rows done",flush=True)
        df=pd.DataFrame(recs); op=ROOT/"data_cache"/f"char_surprisal_{book}.csv"; df.to_csv(op,index=False)
        print(f"saved {op}: {len(df)} chars",flush=True)

if __name__=="__main__": main()
