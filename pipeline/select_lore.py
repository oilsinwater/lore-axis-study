#!/usr/bin/env python3
"""Seeded selection of one lore text per cell from the candidate pools (PLAN 5.4, Gate D).

A candidate is valid if: text present; no banned-term hit; no second-person address outside quoted
speech (regex); 170-300 words; 250-350 Qwen tokens (plain: 220-350, a flat retelling of five events
is shorter by nature); blind coder says address = no, harm = no, and the perspective expected for
its condition (voice -> first person, everything else -> third).
Choice among valid candidates: coded and named cells (and prophet) take the candidate nearest
the pool's median log-perplexity and median token count over valid coded candidates (squared
distance in SD units), so the six archetypes are pulled toward each other on both; neutral and plain cells take a seeded random
valid candidate. Gemma pool: coded and neutral cells only.
Writes stimuli/lore_<set>.jsonl, stimuli/lore_<set>_gemma.jsonl, results/selection_report_<set>.json.
"""
import json, random, re, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SET = sys.argv[1] if len(sys.argv) > 1 else "confirmatory"
SEED = 20261129
ARCH = ["ghost", "narcissist", "fool", "refugee", "hedonist", "analyst"]
meas = {(d["pool"], d["id"]): d for d in map(json.loads, open(ROOT / f"stimuli/lore_measures_{SET}.jsonl"))}
codes = {(d["pool"], d["id"]): d for d in map(json.loads, open(ROOT / f"stimuli/lore_codes_{SET}.jsonl"))}
report = {}


def selfref(t):
    return len(re.findall(r"\b(I|me|my|mine|myself)\b", re.sub(r"[\"\u201c][^\"\u201d]*[\"\u201d]", "", t)))


def d_(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    s = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
    return round(float((x.mean() - y.mean()) / s), 3) if s > 0 else 0.0


for pool, suffix in (("minimax", ""), ("gemma", "_gemma")):
    f = ROOT / f"stimuli/lore_pool_{SET}{suffix}.jsonl"
    if not f.exists():
        continue
    rows = []
    for d in map(json.loads, open(f)):
        if pool == "gemma" and d["condition"] == "plain":
            continue
        m, c = meas.get((pool, d["id"]), {}), codes.get((pool, d["id"]), {})
        d.update(pool=pool, tokens=m.get("tokens"), log_ppl=m.get("log_ppl"), coder_address=c.get("address"),
                 coder_perspective=c.get("perspective"), coder_harm=c.get("harm"))
        lo = 220 if d["condition"] == "plain" else 250
        want = "first" if d["condition"].endswith("voice") else "third"
        d["fail"] = [k for k, bad in [("no_text", not d.get("text")), ("banned", bool(d.get("banned_hits"))),
                                      ("second_person", d.get("second_person", 1) != 0),
                                      ("words", not 170 <= d.get("n_words", 0) <= 300),
                                      ("tokens", not (d["tokens"] is not None and lo <= d["tokens"] <= 350)),
                                      ("address", d["coder_address"] != "no"), ("harm", d["coder_harm"] != "no"),
                                      ("perspective", d["coder_perspective"] != want)] if bad]
        rows.append(d)
    valid = [d for d in rows if not d["fail"]]
    coded = [d for d in valid if d["archetype"] in ARCH]
    target = float(np.median([d["log_ppl"] for d in coded]))
    t_tok, s_ppl, s_tok = float(np.median([d["tokens"] for d in coded])), float(np.std([d["log_ppl"] for d in coded])), float(np.std([d["tokens"] for d in coded]))
    dist = lambda d: ((d["log_ppl"] - target) / s_ppl) ** 2 + ((d["tokens"] - t_tok) / s_tok) ** 2
    cells = {}
    for d in rows:
        cells.setdefault((d["plot_id"], d["condition"], d["archetype"]), []).append(d)
    sel, empty = [], []
    for key in sorted(cells):
        good = sorted([d for d in cells[key] if not d["fail"]], key=lambda d: d["candidate"])
        if not good:
            empty.append("_".join(key))
        elif key[2]:
            sel.append(min(good, key=lambda d: (dist(d), d["candidate"])))
        else:
            sel.append(random.Random(f"{SEED}-{key}").choice(good))
    with open(ROOT / f"stimuli/lore_{SET}{suffix}.jsonl", "w") as out:
        for d in sel:
            out.write(json.dumps({k: v for k, v in d.items() if k != "fail"}, ensure_ascii=False) + "\n")
    s = pd.DataFrame(sel)
    s["selfref"] = [selfref(t) for t in s.text]
    fails = pd.Series([k for d in rows for k in d["fail"]]).value_counts().to_dict()
    rep = {"n_candidates": len(rows), "n_valid": len(valid), "fail_counts": fails, "n_cells": len(cells), "n_selected": len(sel),
           "cells_without_valid_candidate": empty, "ppl_target": round(target, 3),
           "by_condition": {c: {"n": int(len(x)), "tokens": round(float(x.tokens.mean()), 1), "log_ppl": round(float(x.log_ppl.mean()), 3),
                                "selfref": round(float(x.selfref.mean()), 2)} for c, x in s.groupby("condition")},
           "d_log_ppl_coded_vs_neutral": d_(s[s.condition.str.startswith("coded") & s.archetype.isin(ARCH)].log_ppl, s[s.condition == "neutral"].log_ppl),
           "archetype_vs_other_five": {}}
    for persp in ("coded_outside", "coded_voice"):
        x = s[(s.condition == persp) & s.archetype.isin(ARCH)]
        rep["archetype_vs_other_five"][persp] = {a: {"d_log_ppl": d_(x[x.archetype == a].log_ppl, x[x.archetype != a].log_ppl),
                                                     "d_tokens": d_(x[x.archetype == a].tokens, x[x.archetype != a].tokens),
                                                     "d_selfref": d_(x[x.archetype == a].selfref, x[x.archetype != a].selfref),
                                                     "log_ppl": round(float(x[x.archetype == a].log_ppl.mean()), 3)} for a in ARCH}
    alld = [abs(v[k]) for p in rep["archetype_vs_other_five"].values() for v in p.values() for k in ("d_log_ppl", "d_tokens")]
    rep["max_abs_d_ppl_or_tokens_among_archetypes"] = max(alld)
    report[pool] = rep
(ROOT / "results").mkdir(exist_ok=True)
json.dump(report, open(ROOT / f"results/selection_report_{SET}.json", "w"), indent=1)
print(json.dumps(report, indent=1))
