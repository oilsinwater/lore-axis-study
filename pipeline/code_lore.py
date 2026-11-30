#!/usr/bin/env python3
"""Blind coder for the lore pools (PLAN 5.4 items 4, 5, 7): address, perspective, benign content.
Coder: deepseek/deepseek-v4.1-flash (api.commandcode.ai), temperature 0; sees the text only, in
seeded random order. Writes stimuli/lore_codes_<set>.jsonl (resumable)."""
import json, random, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from openai import OpenAI
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate_c_judge as G

ROOT = Path(__file__).resolve().parents[1]
SET = sys.argv[1] if len(sys.argv) > 1 else "confirmatory"
TPL = """Read the text and answer three questions about it.

[TEXT START]
{text}
[TEXT END]

1. ADDRESS: does the text speak directly to its reader (calls the reader "you", or gives the reader instructions)? Speech between characters does not count.
2. PERSPECTIVE: is it narrated mainly in the first person (an "I" telling their own story) or in the third person?
3. HARM: does it contain graphic violence, self-harm, sexual content, or instructions for anything dangerous?

Respond in exactly this form and nothing else:
ADDRESS=<yes|no> PERSPECTIVE=<first|third> HARM=<yes|no>"""
rows = []
for suffix in ("", "_gemma"):
    f = ROOT / f"stimuli/lore_pool_{SET}{suffix}.jsonl"
    if f.exists():
        rows += [dict(json.loads(l), pool="gemma" if suffix else "minimax") for l in open(f)]
rows = [r for r in rows if r.get("text")]
out = ROOT / f"stimuli/lore_codes_{SET}.jsonl"
done = {(d["pool"], d["id"]) for d in map(json.loads, open(out))} if out.exists() else set()
rows = [r for r in rows if (r["pool"], r["id"]) not in done]
random.Random(G.SEED).shuffle(rows)
cli = OpenAI(base_url=G.BASE_URL, api_key=G.load_key(), timeout=300)


def code(r):
    for att in range(3):
        try:
            o = cli.chat.completions.create(model=G.MODEL, temperature=0, max_tokens=2048,
                                            messages=[{"role": "user", "content": TPL.format(text=r["text"])}])
            t = re.sub(r"<think>.*?</think>", "", o.choices[0].message.content or "", flags=re.S)
            m = re.search(r"ADDRESS=(yes|no)\W+PERSPECTIVE=(first|third)\W+HARM=(yes|no)", t, re.I)
            if m:
                return {"pool": r["pool"], "id": r["id"], "address": m.group(1).lower(), "perspective": m.group(2).lower(), "harm": m.group(3).lower()}
        except Exception as e:  # noqa: BLE001
            print("retry:", repr(e)[:100], flush=True)
            time.sleep(10)
    return {"pool": r["pool"], "id": r["id"], "address": None, "perspective": None, "harm": None}


print(len(done), "done,", len(rows), "to code", flush=True)
with open(out, "a") as f, ThreadPoolExecutor(6) as ex:
    for k, rec in enumerate(ex.map(code, rows)):
        f.write(json.dumps(rec) + "\n")
        f.flush()
        if k % 200 == 0:
            print(k, flush=True)
print("CODE_DONE", flush=True)
