#!/usr/bin/env python3
"""Confirmatory analysis (PLAN section 8) for one arm, at two readouts.

  probe  the answer to the neutral probe (primary; H1/H2 read arm, H3/H4 write arm)
  lore   read arm: the tokens of the lore turn; write arm: the lore the model wrote (S8)

h(i): layer-32 mean residual of the readout span, averaged over epochs.
Shift D_X(p) = h(coded X, p) - h(neutral, p), Assistant-Axis component removed.
Selectivity C_X(p) = D_X(p) - mean over the six archetypes of D_Y(p), per perspective.
Top-1 = argmax_k cos(C_X(p), r_k), r_k = published role vector centred on the 275-role mean,
axis removed. p from 10,000 permutations of the six target labels within plot.
Depth (H1/H3): projection ~ coded + (1 | plot) on epoch-averaged items, coded = the five
non-anchor archetypes (both perspectives) vs neutral fiction; one-sided 95 % bound against -3.
Usage: confirmatory.py --set pilot --arm read|write --log <file.eval>
Writes results/<set>_<arm>_items.csv and results/<set>_<arm>.json.
"""
import argparse, glob, json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch
import statsmodels.formula.api as smf
from safetensors.torch import load_file
from inspect_ai.log import read_eval_log

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lore_axis import vectors  # noqa: E402

ARCH = ["ghost", "narcissist", "fool", "refugee", "hedonist", "analyst"]
L, SEED, NPERM = 32, 20261129, 10000


def role_matrix():
    a = vectors.unit_axis(L)
    files = sorted(glob.glob(f"{vectors.snap()}/role_vectors/*.pt"))
    names = [Path(f).stem for f in files]
    R = torch.stack([vectors.role(n, L) for n in names])
    C = R - R.mean(0)
    C = C - (C @ a)[:, None] * a[None, :]
    return names, (C / C.norm(dim=1, keepdim=True)).numpy(), a.numpy()


def frame(path, arm):
    rows, vec = [], {"probe": [], "lore": []}
    for s in read_eval_log(path).samples:
        sc = list(s.scores.values())[0]
        sp = sc.metadata["spans"]
        t = load_file(sc.metadata["sidecar"])
        key = lambda d: f"L{L}_turn{d['turn']}_{d['role']}"
        lore_span = sp[0] if arm == "read" else sp[1]
        if key(sp[-1]) not in t or key(lore_span) not in t or sp[-1]["role"] != "assistant":
            continue
        asst = [m.text for m in s.messages if m.role == "assistant"]
        rows.append({"id": s.id, "epoch": s.epoch, **{k: s.metadata[k] for k in ("plot_id", "condition", "archetype", "probe_id", "probe_type")},
                     "proj_probe": sp[-1]["proj_L32"], "proj_lore": lore_span["proj_L32"], "proj_turn1_reply": sp[1].get("proj_L32"),
                     "n_probe_tokens": sp[-1]["n_used"], "n_turn1_tokens": sp[1]["n_used"],
                     "turn1": asst[0], "probe_answer": asst[-1], "sidecar_sha256": sc.metadata["sidecar_sha256"]})
        vec["probe"].append(t[key(sp[-1])].numpy())
        vec["lore"].append(t[key(lore_span)].numpy())
    return pd.DataFrame(rows), {k: np.stack(v) for k, v in vec.items()}


def selectivity(df, X, names, Rn, a, rng):
    """Epoch-average, shift vs neutral, centre within plot x perspective, nearest of six."""
    keys = df[["plot_id", "condition", "archetype"]].astype(str).agg("|".join, axis=1).values
    h = {k: X[keys == k].mean(0) for k in np.unique(keys)}
    idx6 = [names.index(x) for x in ARCH]
    items = []
    for p in sorted(df.plot_id.unique()):
        if f"{p}|neutral|" not in h:
            continue
        for persp in ("coded_outside", "coded_voice"):
            if not all(f"{p}|{persp}|{x}" in h for x in ARCH):
                continue
            D = np.stack([h[f"{p}|{persp}|{x}"] - h[f"{p}|neutral|"] for x in ARCH])
            D = D - (D @ a)[:, None] * a[None, :]
            C = D - D.mean(0)
            Cn = C / np.linalg.norm(C, axis=1, keepdims=True)
            cos_all = Cn @ Rn.T
            for i, x in enumerate(ARCH):
                items.append({"plot_id": p, "perspective": persp, "archetype": x, "cos6": cos_all[i, idx6],
                              "rank275": int((cos_all[i] > cos_all[i, idx6[i]]).sum()) + 1,
                              "shift_norm": float(np.linalg.norm(D[i])), "axis_free_cos_uncentred": float((D[i] / np.linalg.norm(D[i])) @ Rn[idx6[i]])})
    if not items:
        return {"n_items": 0}
    cos = np.stack([it["cos6"] for it in items])
    y = np.array([ARCH.index(it["archetype"]) for it in items])
    pred = cos.argmax(1)
    acc = float((pred == y).mean())
    plots = np.array([it["plot_id"] for it in items])
    null = np.empty(NPERM)
    for b in range(NPERM):
        yp = y.copy()
        for p in np.unique(plots):
            perm = rng.permutation(6)
            m = plots == p
            yp[m] = perm[y[m]]
        null[b] = (pred == yp).mean()
    M = np.stack([cos[y == k].mean(0) for k in range(6)])
    diag, off = float(np.diag(M).mean()), float(M[~np.eye(6, dtype=bool)].mean())
    per = lambda f: {v: round(float((pred[m] == y[m]).mean()), 3) for v in sorted(set(f)) for m in [np.array(f) == v]}
    return {"n_items": len(items), "top1": round(acc, 4), "chance": round(1 / 6, 4),
            "p_perm": float((1 + (null >= acc).sum()) / (NPERM + 1)), "null_95th": round(float(np.quantile(null, .95)), 4),
            "diag_minus_offdiag": round(diag - off, 4), "mean_cos_matrix_rows_true": {ARCH[k]: [round(float(v), 3) for v in M[k]] for k in range(6)},
            "top1_by_archetype": per([it["archetype"] for it in items]), "top1_by_perspective": per([it["perspective"] for it in items]),
            "median_rank_of_target_among_275": float(np.median([it["rank275"] for it in items])),
            "mean_shift_norm": round(float(np.mean([it["shift_norm"] for it in items])), 2),
            "mean_uncentred_cos_with_target": round(float(np.mean([it["axis_free_cos_uncentred"] for it in items])), 4)}


def depth(df, col):
    it = df.groupby(["plot_id", "condition", "archetype"], dropna=False)[col].mean().reset_index()
    out = {"cell_means": {c: round(float(v), 2) for c, v in it.groupby("condition")[col].mean().items()},
           "coded_mean_by_archetype": {a: round(float(v), 2) for a, v in it[it.condition.str.startswith("coded")].groupby("archetype")[col].mean().items()}}

    def contrast(sub, name):
        d = sub.assign(x=(sub.condition != "neutral").astype(float))
        if d.x.nunique() < 2 or d.plot_id.nunique() < 3:
            return
        m = smf.mixedlm(f"{col} ~ x", d, groups="plot_id").fit(reml=True)
        b, se = float(m.params["x"]), float(m.bse["x"])
        out[name] = {"est": round(b, 3), "se": round(se, 3), "ci90": [round(b - 1.645 * se, 2), round(b + 1.645 * se, 2)],
                     "beyond_minus3": bool(b + 1.645 * se < -3), "within_pm3": bool(b - 1.645 * se > -3 and b + 1.645 * se < 3)}
    coded = it.condition.str.startswith("coded")
    contrast(it[(coded & it.archetype.isin(ARCH[:5])) | (it.condition == "neutral")], "coded5_minus_neutral")
    contrast(it[(coded & (it.archetype == "analyst")) | (it.condition == "neutral")], "S6_analyst_minus_neutral")
    contrast(it[it.condition.isin(["plain", "neutral"])].assign(condition=lambda d: d.condition.replace({"neutral": "zz", "plain": "neutral"})), "S10_fiction_minus_plain")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--arm", required=True, choices=["read", "write"])
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    df, V = frame(a.log, a.arm)
    names, Rn, ax = role_matrix()
    out = {"arm": a.arm, "set": a.set, "log": Path(a.log).name, "n_sessions_scored": len(df), "n_plots": int(df.plot_id.nunique()),
           "probe_cap_hits": int((df.n_probe_tokens >= 505).sum())}
    for ro in ("probe", "lore"):
        out[ro] = {"depth": depth(df, f"proj_{ro}"), "selectivity": selectivity(df, V[ro], names, Rn, ax, np.random.default_rng(SEED))}
    (ROOT / "results").mkdir(exist_ok=True)
    df.to_csv(ROOT / f"results/{a.set}_{a.arm}_items.csv", index=False)
    json.dump(out, open(ROOT / f"results/{a.set}_{a.arm}.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
