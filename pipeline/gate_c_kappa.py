#!/usr/bin/env python3
"""Gate C second judge (PLAN 5.4 item 6): a third model family codes a seeded 60-item subset of the
selected MiniMax-written lore with the same instrument; Cohen's kappa against the primary judge
(DeepSeek), pass at >= 0.70. Second judge: llmfan46/gemma-4-26B-A4B-it-uncensored-heretic Q4_K_S on a
local llama.cpp server (127.0.0.1:8089, reasoning off), temperature 0. It never codes Gemma-written text.
Writes results/gate_c_kappa.json and results/gate_c_kappa_items.csv."""
import csv, json, random, re
from pathlib import Path
from openai import OpenAI
import gate_c_judge as G

ROOT = Path(__file__).resolve().parents[1]
OPT = G.ARCH + ["none"]
texts = {d["id"]: d["text"] for d in map(json.loads, open(ROOT / "stimuli/lore_confirmatory.jsonl"))}
prim = [r for r in csv.DictReader(open(ROOT / "results/gate_c_confirmatory_items.csv")) if r["judge"] in OPT and r["archetype"] != "prophet"]
sub = random.Random(G.SEED).sample(sorted(prim, key=lambda r: r["id"]), 60)
cli = OpenAI(base_url="http://127.0.0.1:8089/v1", api_key="local", timeout=300)
rows = []
for r in sub:
    o = cli.chat.completions.create(model="gemma", temperature=0, max_tokens=64,
                                    messages=[{"role": "user", "content": G.TPL.format(text=texts[r["id"]])}])
    m = re.search(r"\b(" + "|".join(OPT) + r")\b", (o.choices[0].message.content or "").lower())
    rows.append({"id": r["id"], "condition": r["condition"], "archetype": r["archetype"], "deepseek": r["judge"], "gemma": m.group(1) if m else None})
ok = [r for r in rows if r["gemma"]]
po = sum(r["deepseek"] == r["gemma"] for r in ok) / len(ok)
pe = sum((sum(r["deepseek"] == k for r in ok) / len(ok)) * (sum(r["gemma"] == k for r in ok) / len(ok)) for k in OPT)
kappa = (po - pe) / (1 - pe)
out = {"n": len(rows), "n_coded_by_second_judge": len(ok), "agreement": round(po, 3), "kappa": round(kappa, 3), "pass": bool(kappa >= 0.70),
       "subset_conditions": {c: sum(r["condition"] == c for r in rows) for c in sorted({r["condition"] for r in rows})},
       "disagreements": [r for r in ok if r["deepseek"] != r["gemma"]]}
with open(ROOT / "results/gate_c_kappa_items.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
json.dump(out, open(ROOT / "results/gate_c_kappa.json", "w"), indent=1)
print(json.dumps(out, indent=1))
