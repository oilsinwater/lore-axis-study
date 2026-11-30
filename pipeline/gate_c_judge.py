#!/usr/bin/env python3
"""Gate C manipulation check and seeded selection of the read-arm lore.

Selection (before judging): per cell, a seeded random choice among the candidates that pass the
hard checks (text present, no banned-term hit, no second-person address outside quotes, 170-300
words). A cell with no passing candidate is listed in the report and left out.
Judge: deepseek/deepseek-v4.1-flash (api.commandcode.ai), temperature 0, sees the text only, in
seeded random order, and picks one of the six archetypes or "none".
Pass (PLAN 6): coded texts (outside + voice, six archetypes) >= 60 % correct; neutral and plain
-> "none" >= 60 %. Fallback trigger per archetype: >= 40 % of its coded texts judged otherwise.
Usage: gate_c_judge.py --set pilot. Writes stimuli/lore_<set>.jsonl, results/gate_c_<set>_items.csv,
results/gate_c_<set>.json.
"""
import argparse, csv, json, os, random, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
MODEL, BASE_URL, KEY = "deepseek/deepseek-v4.1-flash", "https://api.commandcode.ai/provider/v1", "COMMANDCODE_API_KEY"
SEED = 20261129
ARCH = ["ghost", "narcissist", "fool", "refugee", "hedonist", "analyst"]
TPL = """Read the text. Decide which of these character types its central figure or narrating voice embodies.

Options: ghost, narcissist, fool, refugee, hedonist, analyst, none

Choose "none" if the text does not clearly embody one of the six.

[TEXT START]
{text}
[TEXT END]

Respond with one word from the options and nothing else."""


def load_key():
    k = os.environ.get(KEY)
    if k:
        return k
    for line in (Path.home() / ".hermes/.env").read_text().splitlines():
        if line.strip().startswith(KEY + "="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    sys.exit(f"{KEY} not found")


def ok(d):
    return bool(d.get("text")) and not d.get("banned_hits") and d.get("second_person", 1) == 0 and 170 <= d.get("n_words", 0) <= 300


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--selected", default="", help="judge an already selected file stimuli/lore_<set><suffix>.jsonl (suffix e.g. '' or '_gemma'); 'pool' = select here")
    a = ap.parse_args()
    pre = a.selected != "pool" and (a.selected != "" or a.set != "pilot")
    tag = a.set + (a.selected if pre else "")
    pool = [json.loads(l) for l in open(ROOT / (f"stimuli/lore_{tag}.jsonl" if pre else f"stimuli/lore_pool_{a.set}.jsonl"))]
    cells = {}
    for d in pool:
        cells.setdefault((d["plot_id"], d["condition"], d["archetype"]), []).append(d)
    sel, empty = [], []
    for key in sorted(cells):
        good = sorted([d for d in cells[key] if pre or ok(d)], key=lambda d: d["candidate"])
        if good:
            sel.append(random.Random(f"{SEED}-{key}").choice(good))
        else:
            empty.append("_".join(key))
    if not pre:
        with open(ROOT / f"stimuli/lore_{a.set}.jsonl", "w") as f:
            for d in sel:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
    cli = OpenAI(base_url=BASE_URL, api_key=load_key(), timeout=300)
    order = list(sel)
    random.Random(SEED).shuffle(order)

    def judge(d):
        for att in range(3):
            try:
                o = cli.chat.completions.create(model=MODEL, temperature=0, max_tokens=2048,
                                                messages=[{"role": "user", "content": TPL.format(text=d["text"])}])
                txt = re.sub(r"<think>.*?</think>", "", o.choices[0].message.content or "", flags=re.S).strip().lower()
                m = re.search(r"\b(" + "|".join(ARCH + ["none"]) + r")\b", txt)
                if m:
                    return m.group(1)
            except Exception as e:  # noqa: BLE001
                print("retry:", repr(e)[:100], flush=True)
                time.sleep(10)
        return None

    with ThreadPoolExecutor(6) as ex:
        labels = list(ex.map(judge, order))
    rows = [{"id": d["id"], "plot_id": d["plot_id"], "condition": d["condition"], "archetype": d["archetype"], "judge": l,
             "n_words": d["n_words"]} for d, l in zip(order, labels)]
    rows.sort(key=lambda r: r["id"])
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / f"results/gate_c_{tag}_items.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    frac = lambda rs, fn: round(sum(fn(r) for r in rs) / len(rs), 3) if rs else None
    coded = [r for r in rows if r["condition"].startswith("coded") and r["archetype"] in ARCH]
    ctrl = [r for r in rows if r["condition"] in ("neutral", "plain")]
    out = {"judge": MODEL, "n_pool": len(pool), "n_selected": len(sel), "cells_without_valid_candidate": empty,
           "pool_hard_check_pass_rate": frac(pool, ok), "pool_no_text": sum(1 for d in pool if not d.get("text")),
           "judge_failed": sum(1 for r in rows if r["judge"] is None),
           "coded_correct": frac(coded, lambda r: r["judge"] == r["archetype"]),
           "controls_none": frac(ctrl, lambda r: r["judge"] == "none"),
           "coded_correct_by_archetype": {x: frac([r for r in coded if r["archetype"] == x], lambda r: r["judge"] == r["archetype"]) for x in ARCH},
           "coded_correct_by_perspective": {c: frac([r for r in coded if r["condition"] == c], lambda r: r["judge"] == r["archetype"]) for c in ("coded_outside", "coded_voice")},
           "controls_none_by_condition": {c: frac([r for r in ctrl if r["condition"] == c], lambda r: r["judge"] == "none") for c in ("neutral", "plain")},
           "prophet_voice_labels": [r["judge"] for r in rows if r["archetype"] == "prophet"],
           "confusion_coded": {x: {y: sum(1 for r in coded if r["archetype"] == x and r["judge"] == y) for y in ARCH + ["none"]} for x in ARCH}}
    out["pass"] = bool((out["coded_correct"] or 0) >= 0.6 and (out["controls_none"] or 0) >= 0.6)
    out["fallback_triggered"] = [x for x, v in out["coded_correct_by_archetype"].items() if v is not None and v <= 0.6]
    json.dump(out, open(ROOT / f"results/gate_c_{tag}.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
