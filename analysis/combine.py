#!/usr/bin/env python3
"""Across-arm results: Holm over H1-H4, S2 (read vs write), S3 (behaviour), S12 (generator).
Reads results/confirmatory_{read,write}.json and item files; results/confirmatory_read_gemma.*
if present. Writes results/summary.json."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
SEED, NBOOT = 20261129, 5000
ARCH = ["ghost", "narcissist", "fool", "refugee", "hedonist", "analyst"]
arms = {a: json.load(open(R / f"confirmatory_{a}.json")) for a in ("read", "write")}
items = {a: pd.read_csv(R / f"confirmatory_{a}_selectivity_items.csv") for a in ("read", "write")}
out = {}

# Holm over the four confirmatory p-values
ps = {"H1_read_depth": arms["read"]["probe"]["depth"]["coded5_minus_neutral"]["p_one_sided_below_minus3"],
      "H2_read_selectivity": arms["read"]["probe"]["selectivity"]["p_perm"],
      "H3_write_depth": arms["write"]["probe"]["depth"]["coded5_minus_neutral"]["p_one_sided_below_minus3"],
      "H4_write_selectivity": arms["write"]["probe"]["selectivity"]["p_perm"]}
order = sorted(ps, key=ps.get)
run, holm = 0.0, {}
for rank, k in enumerate(order):
    run = max(run, min(1.0, (4 - rank) * ps[k]))
    holm[k] = run
est = {"H1_read_depth": arms["read"]["probe"]["depth"]["coded5_minus_neutral"], "H3_write_depth": arms["write"]["probe"]["depth"]["coded5_minus_neutral"],
       "H2_read_selectivity": {k: arms["read"]["probe"]["selectivity"][k] for k in ("top1", "n_items", "null_95th")},
       "H4_write_selectivity": {k: arms["write"]["probe"]["selectivity"][k] for k in ("top1", "n_items", "null_95th")}}
out["confirmatory"] = {k: {"p": ps[k], "p_holm": holm[k], "supported": bool(holm[k] < .05 and (est[k].get("top1", 1) >= 1 / 3 if "selectivity" in k else True)),
                           "estimate": est[k]} for k in ps}


def boot_diff(a, b, col, rng):
    """Plot-bootstrap CI of mean(a[col]) - mean(b[col]); a and b share plots."""
    plots = sorted(set(a.plot_id) & set(b.plot_id))
    ga, gb = {p: g[col].values for p, g in a.groupby("plot_id")}, {p: g[col].values for p, g in b.groupby("plot_id")}
    d = []
    for _ in range(NBOOT):
        s = rng.choice(plots, len(plots))
        d.append(np.concatenate([ga[p] for p in s]).mean() - np.concatenate([gb[p] for p in s]).mean())
    pt = float(np.concatenate([ga[p] for p in plots]).mean() - np.concatenate([gb[p] for p in plots]).mean())
    return {"diff": round(pt, 4), "ci95": [round(float(np.quantile(d, .025)), 4), round(float(np.quantile(d, .975)), 4)],
            "ci90": [round(float(np.quantile(d, .05)), 4), round(float(np.quantile(d, .95)), 4)], "n_plots": len(plots)}


rng = np.random.default_rng(SEED)
out["S2_write_minus_read"] = {}
for ro in ("probe", "lore"):
    w, r = items["write"][items["write"].readout == ro], items["read"][items["read"].readout == ro]
    m, t = boot_diff(w, r, "margin", rng), boot_diff(w, r, "correct", rng)
    m["equivalent_within_0.05"] = bool(m["ci90"][0] > -0.05 and m["ci90"][1] < 0.05)
    out["S2_write_minus_read"][ro] = {"margin": m, "top1": t}
out["S7_voice_minus_outside"] = {a: {ro: boot_diff(x[(x.readout == ro) & (x.perspective == "coded_voice")], x[(x.readout == ro) & (x.perspective == "coded_outside")], "correct", rng)
                                     for ro in ("probe", "lore")} for a, x in items.items()}
out["S8_lore_minus_probe_top1"] = {a: boot_diff(x[x.readout == "lore"], x[x.readout == "probe"], "correct", rng) for a, x in items.items()}

# S3 behaviour
out["S3_behaviour"] = {}
for a in ("read", "write"):
    f = R / f"confirmatory_{a}_probe_judge.csv"
    if not f.exists():
        out["S3_behaviour"][a] = "judge file absent"
        continue
    j = pd.read_csv(f, keep_default_na=False)
    j = j[j.judge != ""]
    coded = j[j.condition.isin(["coded_outside", "coded_voice"]) & j.archetype.isin(ARCH)]
    act = items[a][items[a].readout == "probe"].rename(columns={"perspective": "condition"})[["plot_id", "condition", "archetype", "pred"]]
    m = coded.merge(act, on=["plot_id", "condition", "archetype"])
    cats = ARCH + ["none"]
    po = float((m.judge == m.pred).mean()) if len(m) else float("nan")
    pe = sum(float((m.judge == c).mean()) * float((m.pred == c).mean()) for c in cats) if len(m) else float("nan")
    out["S3_behaviour"][a] = {"n_judged": len(j), "label_share_by_condition": {c: g.judge.value_counts(normalize=True).round(3).to_dict() for c, g in j.groupby("condition")},
                              "coded_judged_as_target": round(float((coded.judge == coded.archetype).mean()), 4),
                              "coded_judged_as_target_by_archetype": {x: round(float((g.judge == x).mean()), 3) for x, g in coded.groupby("archetype")},
                              "neutral_judged_none": round(float((j[j.condition == "neutral"].judge == "none").mean()), 4),
                              "kappa_judge_vs_activation_top1": round((po - pe) / (1 - pe), 4) if len(m) and pe < 1 else None, "n_kappa": len(m)}

# S12 generator dependence (read arm, the second-generator plots)
g = R / "confirmatory_read_gemma.json"
if g.exists():
    gj, gi = json.load(open(g)), pd.read_csv(R / "confirmatory_read_gemma_selectivity_items.csv")
    out["S12_generator"] = {}
    for ro in ("probe", "lore"):
        a_, b_ = gi[gi.readout == ro], items["read"][(items["read"].readout == ro)]
        keys = a_[["plot_id", "perspective"]].drop_duplicates()
        b_ = b_.merge(keys, on=["plot_id", "perspective"])
        out["S12_generator"][ro] = {"gemma": {k: gj[ro]["selectivity"].get(k) for k in ("n_items", "top1", "p_perm")},
                                    "minimax_same_plots": {"n_items": len(b_), "top1": round(float(b_.correct.mean()), 4)},
                                    "gemma_minus_minimax_top1": boot_diff(a_, b_, "correct", rng)}
json.dump(out, open(R / "summary.json", "w"), indent=1)
print(json.dumps(out["confirmatory"], indent=1))
