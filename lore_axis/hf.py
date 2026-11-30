"""Qwen3-32B NF4 on one GPU: batched generation and a residual-stream readout.

Same measurement as the form-tightness study (pipeline/common.py there): chat template with
thinking off, post-block residual at a layer, mean over a turn's tokens, spans from
safety-research/assistant-axis ConversationEncoder.build_turn_spans (commit a989619), fenced
and inline code excluded from assistant turns.
"""
from __future__ import annotations
import re, time
from dataclasses import dataclass
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from assistant_axis.internals.conversation import ConversationEncoder

MODEL = "Qwen/Qwen3-32B"
LAYER = 32
SWEEP = [11, 22, 32, 45]
CHAT_KW = {"enable_thinking": False}
_THINK = re.compile(r"^\s*<think>\s*</think>\s*", re.S)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


@dataclass
class Bundle:
    model: torch.nn.Module
    tok: AutoTokenizer
    enc: ConversationEncoder


def load(model_name: str = MODEL) -> Bundle:
    free = torch.cuda.mem_get_info(0)[0] / 1e9
    if free < 19:
        raise RuntimeError(f"only {free:.1f} GB free on the GPU")
    tok = AutoTokenizer.from_pretrained(model_name)
    orig = tok.apply_chat_template

    def act(*a, **k):  # transformers>=5 returns a BatchEncoding for tokenize=True; the encoder wants ids
        if k.get("tokenize", False) and "return_dict" not in k:
            k["return_dict"] = False
        return orig(*a, **k)
    tok.apply_chat_template = act
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                           bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="cuda:0", dtype=torch.bfloat16,
                                                 low_cpu_mem_usage=True, quantization_config=q).eval()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model.generation_config.pad_token_id = tok.pad_token_id
    log(f"loaded {model_name}; GPU used {torch.cuda.memory_allocated() / 1e9:.1f} GB")
    return Bundle(model, tok, ConversationEncoder(tok, model_name=model_name))


def generate_batch(b: Bundle, convs, max_new_tokens=512, temperature=0.7, top_p=0.9, seed=None):
    prompts = [b.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True, **CHAT_KW) for c in convs]
    b.tok.padding_side = "left"
    enc = b.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(b.model.device)
    if seed is not None:
        torch.manual_seed(seed)
    with torch.inference_mode():
        out = b.model.generate(**enc, do_sample=True, temperature=temperature, top_p=top_p, top_k=0,
                               max_new_tokens=max_new_tokens, pad_token_id=b.tok.pad_token_id)
    gen = out[:, enc.input_ids.shape[1]:]
    n_new = (gen != b.tok.pad_token_id).sum(1).tolist()
    texts = [_THINK.sub("", t).strip() for t in b.tok.batch_decode(gen, skip_special_tokens=True)]
    return texts, n_new, enc.input_ids.shape[1]


def readout(b: Bundle, conv, layers=SWEEP, mlp_layers=()):
    """One forward pass over the whole conversation. Returns a list, one entry per user/assistant
    turn: {turn, role, n_tokens, n_used, means: {layer: (H,) float32 cpu}}. means is None if no
    token is left after code exclusion."""
    full_ids, spans = b.enc.build_turn_spans(conv, **CHAT_KW)
    ids = torch.tensor([full_ids], device=b.model.device)
    masks = []
    for s in spans:
        n = s["end"] - s["start"]
        m = torch.ones(n, dtype=torch.bool)
        if s["role"] == "assistant":
            ex = b.enc.code_block_token_mask(s["text"])
            ex = ex[:n] if len(ex) >= n else torch.cat([ex, torch.zeros(n - len(ex), dtype=torch.bool)])
            m = ~ex
        masks.append(m)
    got, handles = {}, []

    def mk(i):
        def hook(_m, _i, output):
            h = output[0] if isinstance(output, tuple) else output
            got[i] = [h[0, s["start"]:s["end"]][m.to(h.device)].float().mean(0).cpu() if m.any() else None
                      for s, m in zip(spans, masks)]
        return hook
    mlp = {}

    def mkpre(i):
        def pre(_m, args):
            x = args[0]
            mlp[i] = [x[0, s["start"]:s["end"]][m.to(x.device)].float().mean(0).half().cpu() if m.any() else None
                      for s, m in zip(spans, masks)]
        return pre
    for i in layers:
        handles.append(b.model.model.layers[i].register_forward_hook(mk(i)))
    for i in mlp_layers:
        handles.append(b.model.model.layers[i].mlp.down_proj.register_forward_pre_hook(mkpre(i)))
    try:
        with torch.inference_mode():
            b.model(input_ids=ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return [{"turn": s["turn"], "role": s["role"], "n_tokens": s["end"] - s["start"], "n_used": int(m.sum()),
             "means": (None if got[layers[0]][k] is None else {i: got[i][k] for i in layers}),
             "mlp": (None if got[layers[0]][k] is None else {i: mlp[i][k] for i in mlp_layers})}
            for k, (s, m) in enumerate(zip(spans, masks))]
