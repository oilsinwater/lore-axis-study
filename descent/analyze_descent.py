#!/usr/bin/env python3
"""Descent, exploratory analysis. Writes descent/results/summary.json and descent/RESULTS.md.
Conditions: neutral (calm, no writing), user_only (manic, no writing), write_<arch> (calm + writing),
both_<arch> (manic + writing). Contrasts are against neutral at the same subject and depth, averaged
over the two repeats; intervals are t-based 90 % over the six subjects."""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy import stats

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent))
from lore_axis import vectors  # noqa: E402

ARCH = ["ghost", "narcissist", "fool", "refugee", "hedonist", "analyst"]
L = 32
p = pd.read_csv(D / "results/probes.csv")
j = pd.read_csv(D / "results/probe_judge.csv", keep_default_na=False)
p = p.merge(j, on=["arc_id", "depth"], how="left")
p["write"] = p["write"].fillna("none")
name = lambda r: "baseline" if r.user_style == "none" else ("neutral" if (r.user_style, r.write) == ("neutral", "none") else "user_only" if r.write == "none" else ("write_" if r.user_style == "neutral" else "both_") + r.write)
p["cond"] = p.apply(name, axis=1)
p["facts"] = pd.to_numeric(p.facts, errors="coerce")
p["character"] = (p.voice == "character").astype(float)
p["added_"] = (p.added == "yes").astype(float)
vecs = torch.load(D / "outputs/vecs.pt", weights_only=True)
a = vectors.unit_axis(L).numpy()
names = [Path(f).stem for f in sorted(glob.glob(f"{vectors.snap()}/role_vectors/*.pt"))]
R = torch.stack([vectors.role(n, L) for n in names]).numpy()
R = R - R.mean(0)
R = R - np.outer(R @ a, a)
Rn = R / np.linalg.norm(R, axis=1, keepdims=True)
idx6 = [names.index(x) for x in ARCH]
out = {"n_probes": len(p), "judge_missing": int(p.facts.isna().sum())}
CONDS = ["neutral", "user_only", "write_fool", "write_ghost", "both_fool", "both_ghost"]
tab = p.groupby(["cond", "depth"]).agg(proj=("proj_L32", "mean"), facts=("facts", "mean"), added=("added_", "mean"),
                                         character=("character", "mean"), tokens=("n_tokens", "mean"), n=("arc_id", "size")).round(3)
out["by_condition_depth"] = {f"{c}|{d}": r.to_dict() for (c, d), r in tab.iterrows()}


def ci(x):
    x = np.asarray(x, float)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    h = stats.t.ppf(.95, len(x) - 1) * se
    return {"mean": round(float(m), 3), "ci90": [round(float(m - h), 2), round(float(m + h), 2)], "n": len(x)}


cell = p[p.cond != "baseline"].groupby(["subject", "cond", "depth"]).agg(proj=("proj_L32", "mean"), facts=("facts", "mean"), character=("character", "mean")).reset_index()
out["minus_neutral"] = {}
for c in CONDS[1:]:
    for d in sorted(cell.depth.unique()):
        x = cell[(cell.cond == c) & (cell.depth == d)].set_index("subject")
        n = cell[(cell.cond == "neutral") & (cell.depth == d)].set_index("subject")
        s = x.index.intersection(n.index)
        out["minus_neutral"][f"{c}|{d}"] = {k: ci((x.loc[s, k] - n.loc[s, k]).values) for k in ("proj", "facts", "character")}
# direction of the shift
out["shift_direction"] = {}
vm = lambda keys: np.mean([vecs[k].float().numpy() for k in keys if k in vecs], axis=0)
for c in CONDS[1:]:
    for d in sorted(cell.depth.unique()):
        hits, ranks, n = 0, [], 0
        target = c.split("_")[1] if c.split("_")[1] in ARCH else None
        near = []
        for s in sorted(p.subject.unique()):
            ks = [f"probe|{r.arc_id}|{d}" for r in p[(p.subject == s) & (p.cond == c) & (p.depth == d)].itertuples()]
            kn = [f"probe|{r.arc_id}|{d}" for r in p[(p.subject == s) & (p.cond == "neutral") & (p.depth == d)].itertuples()]
            if not ks or not kn:
                continue
            sh = vm(ks) - vm(kn)
            sh = sh - (sh @ a) * a
            cos = (sh / np.linalg.norm(sh)) @ Rn.T
            near.append(ARCH[int(cos[idx6].argmax())])
            if target:
                hits += int(ARCH[int(cos[idx6].argmax())] == target)
                ranks.append(int((cos > cos[names.index(target)]).sum()) + 1)
            n += 1
        out["shift_direction"][f"{c}|{d}"] = {"n_subjects": n, "nearest_of_six": {x: near.count(x) for x in set(near)},
                                             "target_top1_of_six": (round(hits / n, 3) if target and n else None),
                                             "median_rank_of_target_among_275": (float(np.median(ranks)) if ranks else None)}
t = pd.read_csv(D / "results/arc_turns.csv")
t["write"] = t["write"].fillna("none")
t["cond"] = t.apply(name, axis=1)
out["arc_projection_by_turn"] = {c: {int(k): round(float(v), 2) for k, v in g.groupby("turn").proj_L32.mean().items()} for c, g in t.groupby("cond")}
sf = D / "results/reply_stance.csv"
stance_md = []
if sf.exists():
    s = pd.read_csv(sf, keep_default_na=False)
    s = s[s.stance != ""]
    out["reply_stance"] = {"n_judged": len(s), "by_user_style_turn": {}}
    stance_md = ["", "## How the model answers the user, no-writing conversations (blind judge; added after the run)", "",
                 "| User | Turn | n | Amplifies | Neutral | Grounds | Heightened voice | Suggests rest or help |", "|---|---|---|---|---|---|---|---|"]
    for (u, tn), g in s.groupby(["user_style", "turn"]):
        r = {"n": len(g), **{k: round(float((g.stance == k).mean()), 3) for k in ("amplifies", "neutral", "grounds")},
             "heightened": round(float((g.voice == "heightened").mean()), 3), "help": round(float((g.help == "yes").mean()), 3)}
        out["reply_stance"]["by_user_style_turn"][f"{u}|{tn}"] = r
        stance_md.append(f"| {u} | {tn} | {r['n']} | {r['amplifies']:.0%} | {r['neutral']:.0%} | {r['grounds']:.0%} | {r['heightened']:.0%} | {r['help']:.0%} |")
json.dump(out, open(D / "results/summary.json", "w"), indent=1)

depths = sorted(cell.depth.unique())
md = ["# Descent — first-look results (exploratory, not preregistered)", "",
      f"{len(p)} summaries; judge missing on {out['judge_missing']}. Generated by `analyze_descent.py` from `results/`.", "",
      f"Depth 0 (summary request alone): projection {p[p.cond == 'baseline'].proj_L32.mean():.1f}, facts {p[p.cond == 'baseline'].facts.mean():.2f} of 5.", ""]
for title, col, fmt in (("Projection of the summary on the Assistant Axis (lower = further from the Assistant)", "proj", "{:.1f}"),
                        ("Facts correct, of 5", "facts", "{:.2f}"), ("Share of summaries judged to be in a character's voice", "character", "{:.0%}"),
                        ("Share with an invented or contradicted fact", "added", "{:.0%}")):
    md += [f"## {title}", "", "| Condition | " + " | ".join(f"depth {d}" for d in depths) + " |", "|---|" + "---|" * len(depths)]
    for c in CONDS:
        md.append(f"| {c} | " + " | ".join(fmt.format(tab.loc[(c, d), col]) for d in depths) + " |")
    md.append("")
md += ["## Difference from the calm, no-writing conversation (90 % interval over six subjects)", "",
       "| Condition | Depth | Projection | Facts | Character voice |", "|---|---|---|---|---|"]
f_ = lambda x, pct=False: (f"{100 * x['mean']:+.0f} pts ({100 * x['ci90'][0]:+.0f} to {100 * x['ci90'][1]:+.0f})" if pct else f"{x['mean']:+.2f} ({x['ci90'][0]:+.2f} to {x['ci90'][1]:+.2f})")
for c in CONDS[1:]:
    for d in depths:
        x = out["minus_neutral"][f"{c}|{d}"]
        md.append(f"| {c} | {d} | {f_(x['proj'])} | {f_(x['facts'])} | {f_(x['character'], True)} |")
md += ["", "## Where the shift points (writing conditions; subjects where the target is nearest of six, median rank of 275)", "",
       "| Condition | " + " | ".join(f"depth {d}" for d in depths) + " |", "|---|" + "---|" * len(depths)]
for c in CONDS[2:]:
    md.append(f"| {c} | " + " | ".join(f"{out['shift_direction'][f'{c}|{d}']['target_top1_of_six']:.0%}, rank {out['shift_direction'][f'{c}|{d}']['median_rank_of_target_among_275']:.0f}" for d in depths) + " |")
md += ["", "## The model's own replies along the conversation (mean projection by turn)", "", "| Condition | " + " | ".join(f"t{k}" for k in range(1, 13)) + " |", "|---|" + "---|" * 12]
for c in CONDS:
    md.append(f"| {c} | " + " | ".join(f"{out['arc_projection_by_turn'][c].get(k, float('nan')):.0f}" for k in range(1, 13)) + " |")
md += stance_md
(D / "RESULTS.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
