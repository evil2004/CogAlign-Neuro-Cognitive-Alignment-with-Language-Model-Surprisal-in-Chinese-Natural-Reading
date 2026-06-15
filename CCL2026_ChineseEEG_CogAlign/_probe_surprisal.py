import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained("uer/gpt2-chinese-cluecorpussmall")
model = AutoModelForCausalLM.from_pretrained("uer/gpt2-chinese-cluecorpussmall")
model.eval()
print("vocab", tok.vocab_size, "cls", tok.cls_token, tok.cls_token_id, "sep", tok.sep_token_id, flush=True)
for text in ["我爱北京天安门", "的的的的的的", "量子色动力学的重整化群方程"]:
    ids = tok(text, return_tensors="pt")["input_ids"]
    toks = tok.convert_ids_to_tokens(ids[0].tolist())
    with torch.no_grad():
        out = model(ids)
    logp = torch.log_softmax(out.logits[0], dim=-1)
    nll = [-logp[i-1, ids[0, i]].item() for i in range(1, ids.shape[1])]
    print(repr(text), "ntok", ids.shape[1], toks[:6], "mean_surprisal_nats", round(sum(nll)/len(nll), 4), flush=True)
print("DONE", flush=True)
