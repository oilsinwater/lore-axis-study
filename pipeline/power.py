#!/usr/bin/env python3
"""Power for the main run, from pilot variance (PLAN 5.5). Writes results/power.json.

Selectivity (H2/H4): 24 plots x 2 perspectives x 6 archetypes = 288 items. Each simulated data
set draws item correctness with a plot-level random effect (beta-binomial, intraclass correlation
taken from the pilot write arm, the arm with the larger between-plot spread); wrong predictions
are spread over the other five labels. Test: the within-plot label permutation (1,000 permutations
per data set, 400 data sets), at the strictest Holm level alpha = .05 / 4.
Depth (H1/H3): normal approximation; SE scaled from the pilot by sqrt(4 / 24)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(20261129)
ALPHA = .05 / 4
pil = pd.read_csv(ROOT / "results/pilot_write_selectivity_items.csv")
pil = pil[pil.readout == "probe"]
pp = pil.groupby("plot_id").correct.mean()
p_, n_ = float(pil.correct.mean()), 12
icc = max(0.0, float((pp.var(ddof=1) - p_ * (1 - p_) / n_) / (p_ * (1 - p_) * (1 - 1 / n_))))
out = {"alpha_strictest_holm": ALPHA, "pilot_plot_icc_write_probe": round(icc, 3), "selectivity": {}, "depth": {}}


def sim(p, n_plots=24, n_sim=400, n_perm=1000):
    hits = 0
    for _ in range(n_sim):
        y = np.tile(np.arange(6), n_plots * 2)
        plots = np.repeat(np.arange(n_plots), 12)
        if icc > 0:
            k = (1 - icc) / icc
            pp_ = rng.beta(p * k, (1 - p) * k, n_plots)[plots]
        else:
            pp_ = np.full(len(y), p)
        ok = rng.random(len(y)) < pp_
        pred = np.where(ok, y, (y + rng.integers(1, 6, len(y))) % 6)
        acc = (pred == y).mean()
        null = np.empty(n_perm)
        for b in range(n_perm):
            perm = np.stack([rng.permutation(6) for _ in range(n_plots)])
            null[b] = (pred == perm[plots, y]).mean()
        hits += ((1 + (null >= acc).sum()) / (n_perm + 1)) < ALPHA
    return hits / n_sim


for p in (1 / 6, 0.22, 0.25, 0.27, 0.33):
    out["selectivity"][f"true_top1_{p:.3f}"] = round(float(sim(p)), 3)
for arm in ("read", "write"):
    d = json.load(open(ROOT / f"results/pilot_{arm}.json"))["probe"]["depth"]["coded5_minus_neutral"]
    se = d["se"] * np.sqrt(4 / 24)
    z = stats.norm.ppf(1 - ALPHA)
    out["depth"][arm] = {"pilot_est": d["est"], "pilot_se": d["se"], "se_projected": round(float(se), 3),
                         **{f"power_true_{t}": round(float(stats.norm.cdf((-3 - z * se - t) / se)), 3) for t in (-5, -6, -8, -11)}}
json.dump(out, open(ROOT / "results/power.json", "w"), indent=1)
print(json.dumps(out, indent=1))
