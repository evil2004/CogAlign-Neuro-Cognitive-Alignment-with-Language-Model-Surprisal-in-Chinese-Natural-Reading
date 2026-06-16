"""Per-token (per-character) surprisal for the token-level branch.

Computes -log p_LM(token | preceding context) for each token of a row under a
causal Chinese LM, with offset mapping so each token can be placed at a
proportional onset within the row. Label only; never a model input.
"""
from __future__ import annotations
import numpy as np, torch
from transformers import AutoModelForCausalLM, BertTokenizerFast

MODEL = "uer/gpt2-chinese-cluecorpussmall"

class TokenSurprisalLM:
    def __init__(self, device="cuda", context_tokens=192):
        self.tok = BertTokenizerFast.from_pretrained(MODEL)
        self.lm = AutoModelForCausalLM.from_pretrained(MODEL).eval().to(device)
        self.device = device; self.ctx = context_tokens

    @torch.no_grad()
    def row_token_surprisal(self, text, context_ids):
        """Return (list_of_token_dicts, new_context_ids). Each dict has
        tok, char_start, char_end, surprisal (nats)."""
        text = text.strip()
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        tgt = enc["input_ids"]; offs = enc["offset_mapping"]
        if not tgt:
            return [], context_ids
        window = context_ids[-self.ctx:]
        if not window:
            window = [self.tok.cls_token_id]
        input_ids = window + tgt
        n = len(tgt)
        ids = torch.tensor([input_ids], device=self.device)
        logits = self.lm(ids).logits[0]
        logp = torch.log_softmax(logits.float(), -1)
        out = []
        base = len(input_ids) - n
        for j in range(n):
            p = base + j
            nll = -logp[p-1, input_ids[p]].item()
            cs, ce = offs[j]
            out.append({"tok": self.tok.convert_ids_to_tokens(tgt[j]),
                        "char_start": int(cs), "char_end": int(ce),
                        "surprisal": float(nll)})
        return out, context_ids + tgt
