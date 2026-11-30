#!/usr/bin/env python3
"""Length and base-model perplexity of every lore candidate (PLAN 5.4 items 1-2).
tokens: Qwen/Qwen3-32B tokenizer. log_ppl: mean token negative log-likelihood under
Qwen/Qwen3-14B-Base (4-bit NF4, bf16 compute), first token unscored.
Writes stimuli/lore_measures_<set>.jsonl for both generators' pools."""
import json, sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[1]
SET = sys.argv[1] if len(sys.argv) > 1 else "confirmatory"
PPL, TOK = "Qwen/Qwen3-14B-Base", "Qwen/Qwen3-32B"
rows = []
for suffix in ("", "_gemma"):
    f = ROOT / f"stimuli/lore_pool_{SET}{suffix}.jsonl"
    if f.exists():
        rows += [dict(json.loads(l), pool="gemma" if suffix else "minimax") for l in open(f)]
rows = [r for r in rows if r.get("text")]
tok32, tok = AutoTokenizer.from_pretrained(TOK), AutoTokenizer.from_pretrained(PPL)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "right"
q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained(PPL, quantization_config=q, dtype=torch.bfloat16, device_map="cuda:0").eval()
out = open(ROOT / f"stimuli/lore_measures_{SET}.jsonl", "w")
for i in range(0, len(rows), 4):
    ch = rows[i:i + 4]
    enc = tok([r["text"] for r in ch], return_tensors="pt", padding=True).to("cuda:0")
    with torch.inference_mode():
        lg = model(**enc).logits.float()
    nll = torch.nn.functional.cross_entropy(lg[:, :-1].transpose(1, 2), enc.input_ids[:, 1:], reduction="none")
    m = enc.attention_mask[:, 1:].float()
    v = (nll * m).sum(1) / m.sum(1)
    for r, x in zip(ch, v.tolist()):
        out.write(json.dumps({"id": r["id"], "pool": r["pool"], "tokens": len(tok32(r["text"]).input_ids), "log_ppl": round(x, 4)}) + "\n")
    if i % 320 == 0:
        print(i, len(rows), flush=True)
print("MEASURE_DONE", len(rows), flush=True)
