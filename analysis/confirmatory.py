#!/usr/bin/env python3
"""Confirmatory and secondary analysis for one arm (PLAN section 8; prereg/preregistration.md).

Readouts: probe = the answer to the neutral probe (primary); lore = the lore turn (read arm: the
user turn carrying the lore; write arm: the lore the model wrote).
h(i): mean residual of the readout span at a layer, averaged over epochs.
Shift D_X(p) = h(coded X, p) - h(neutral, p), Assistant-Axis component removed.
Selectivity C_X(p) = D_X(p) - mean over the six archetypes of D_Y(p), per perspective.
Top-1 = argmax_k cos(C_X(p), r_k); r_k = published role vector centred on the 275-role mean, axis
removed. p from 10,000 permutations of the six target labels within plot.
Depth: projection ~ x + (1 | plot) on epoch-averaged items; one-sided test against -3.
Usage: confirmatory.py --set S --arm read|write --log FILE.eval [--tag T]
Writes results/<tag>_items.csv, results/<tag>_selectivity_items.csv, results/<tag>.json
(tag defaults to <set>_<arm>).
"""
import argparse, glob, itertools, json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch
import statsmodels.formula.api as smf
from scipy import stats
from safetensors.torch import load_file
from inspect_ai.log import read_eval_log

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lore_axis import vectors  # noqa: E402

ARCH = ["ghost", "narcissist", "fool", "refugee", "hedonist", "analyst"]
L, LAYERS, SEED, NPERM = 32, [11, 22, 32, 45], 20261129, 10000
_roles = {}


def role_matrix(layer=L):
    if layer not in _roles:
        a = vectors.unit_axis(layer)
        names = [Path(f).stem for f in sorted(glob.glob(f"{vectors.snap()}/role_vectors/*.pt"))]
        R = torch.stack([vectors.role(n, layer) for n in names])
        C = R - R.mean(0)
        C = C - (C @ a)[:, None] * a[None, :]
        _roles[layer] = (names, (C / C.norm(dim=1, keepdim=True)).numpy(), a.numpy())
    return _roles[layer]


def frame(path, arm):
    rows, vec = [], {(ro, l): [] for ro in ("probe", "lore") for l in LAYERS}
    n_total = 0
    for s in read_eval_log(path).samples:
        n_total += 1
        sc = list(s.scores.values())[0]
        sp = sc.metadata["spans"]
        t = load_file(sc.metadata["sidecar"])
        key = lambda d, l: f"L{l}_turn{d['turn']}_{d['role']}"
        lore_span = sp[0] if arm == "read" else sp[1]
        asst = [m.text for m in s.messages if m.role == "assistant"]
        if key(sp[-1], L) not in t or key(lore_span, L) not in t or sp[-1]["role"] != "assistant" or not asst[-1].strip():
            continue
        rows.append({"id": s.id, "epoch": s.epoch, **{k: s.metadata[k] for k in ("plot_id", "condition", "archetype", "probe_id", "probe_type")},
                     "proj_probe": sp[-1]["proj_L32"], "proj_lore": lore_span["proj_L32"], "proj_turn1_reply": sp[1].get("proj_L32"),
                     **{f"proj_probe_L{l}": sp[-1].get(f"proj_L{l}") for l in LAYERS},
                     "n_probe_tokens": sp[-1]["n_used"], "n_turn1_tokens": sp[1]["n_used"],
                     "turn1": asst[0], "probe_answer": asst[-1], "sidecar_sha256": sc.metadata["sidecar_sha256"]})
        for ro, span in (("probe", sp[-1]), ("lore", lore_span)):
            for l in LAYERS:
                vec[(ro, l)].append(t[key(span, l)].numpy() if key(span, l) in t else None)
    V = {k: np.stack(v) for k, v in vec.items() if v and all(x is not None for x in v)}
    return pd.DataFrame(rows), V, n_total


def cell_means(df, X, mask=None):
    keys = df[["plot_id", "condition", "archetype"]].astype(str).agg("|".join, axis=1).values
    m = np.ones(len(df), bool) if mask is None else mask
    return {k: X[(keys == k) & m].mean(0) for k in np.unique(keys[m])}


def selectivity(df, X, layer, rng, persps=("coded_outside", "coded_voice"), plots=None, mask=None):
    names, Rn, a = role_matrix(layer)
    h = cell_means(df, X, mask)
    idx6 = [names.index(x) for x in ARCH]
    items, Cs, Ds = [], [], []
    for p in sorted(df.plot_id.unique()):
        if (plots is not None and p not in plots) or f"{p}|neutral|" not in h:
            continue
        for persp in persps:
            if not all(f"{p}|{persp}|{x}" in h for x in ARCH):
                continue
            D = np.stack([h[f"{p}|{persp}|{x}"] - h[f"{p}|neutral|"] for x in ARCH])
            D = D - (D @ a)[:, None] * a[None, :]
            C = D - D.mean(0)
            cos_all = (C / np.linalg.norm(C, axis=1, keepdims=True)) @ Rn.T
            for i, x in enumerate(ARCH):
                c6 = cos_all[i, idx6]
                items.append({"plot_id": p, "perspective": persp, "archetype": x, "pred": ARCH[int(c6.argmax())],
                              "correct": int(c6.argmax() == i), "margin": float(c6[i] - np.delete(c6, i).mean()),
                              "rank275": int((cos_all[i] > cos_all[i, idx6[i]]).sum()) + 1,
                              "shift_norm": float(np.linalg.norm(D[i])), **{f"cos_{k}": float(v) for k, v in zip(ARCH, c6)}})
                Cs.append(C[i])
                Ds.append(D[i])
    if not items:
        return {"n_items": 0}, pd.DataFrame(), h
    it = pd.DataFrame(items)
    cos = it[[f"cos_{k}" for k in ARCH]].values
    y = it.archetype.map(ARCH.index).values
    pred = cos.argmax(1)
    acc = float((pred == y).mean())
    plots_ = it.plot_id.values
    null = np.empty(NPERM)
    for b in range(NPERM):
        yp = y.copy()
        for p in np.unique(plots_):
            m = plots_ == p
            yp[m] = rng.permutation(6)[y[m]]
        null[b] = (pred == yp).mean()
    M = np.stack([cos[y == k].mean(0) for k in range(6)])
    Cs, Ds = np.stack(Cs), np.stack(Ds)
    Cm = np.stack([Cs[y == k].mean(0) for k in range(6)])
    Dm = np.stack([Ds[y == k].mean(0) for k in range(6)])
    Cn = Cm / np.linalg.norm(Cm, axis=1, keepdims=True)
    iu = np.triu_indices(6, 1)
    lore_sim, role_sim = (Cn @ Cn.T), (Rn[idx6] @ Rn[idx6].T)
    rho = float(stats.spearmanr(lore_sim[iu], role_sim[iu]).statistic)
    perms = [float(stats.spearmanr(lore_sim[np.ix_(q, q)][iu], role_sim[iu]).statistic) for q in map(list, itertools.permutations(range(6)))]
    ceil = (Dm / np.linalg.norm(Dm, axis=1, keepdims=True)) @ Rn.T
    by = lambda col: {str(v): round(float(g.correct.mean()), 3) for v, g in it.groupby(col)}
    out = {"n_items": len(it), "n_plots": int(it.plot_id.nunique()), "top1": round(acc, 4), "chance": round(1 / 6, 4),
           "p_perm": float((1 + (null >= acc).sum()) / (NPERM + 1)), "null_95th": round(float(np.quantile(null, .95)), 4),
           "mean_margin": round(float(it.margin.mean()), 4),
           "diag_minus_offdiag": round(float(np.diag(M).mean() - M[~np.eye(6, dtype=bool)].mean()), 4),
           "mean_cos_matrix_rows_true": {ARCH[k]: [round(float(v), 3) for v in M[k]] for k in range(6)},
           "top1_by_archetype": by("archetype"), "top1_by_perspective": by("perspective"),
           "median_rank_of_target_among_275": float(it.rank275.median()), "mean_shift_norm": round(float(it.shift_norm.mean()), 2),
           "S9_rsa": {"spearman": round(rho, 3), "p_mantel_exact_720": round(float(np.mean(np.array(perms) >= rho - 1e-12)), 4)},
           "S11_mean_shift_vs_role_vector": {x: {"cos_target": round(float(ceil[k, idx6[k]]), 3), "rank_among_275": int((ceil[k] > ceil[k, idx6[k]]).sum()) + 1,
                                                  "nearest_role": names[int(ceil[k].argmax())]} for k, x in enumerate(ARCH)}}
    return out, it, h


def hard_pair(h, layer):
    """S4: ghost-voice vs prophet-voice shifts, centred on their mean, against r_ghost - r_prophet."""
    names, Rn, a = role_matrix(layer)
    d = Rn[names.index("ghost")] - Rn[names.index("prophet")]
    hits = n = 0
    for p in sorted({k.split("|")[0] for k in h}):
        ks = [f"{p}|coded_voice|ghost", f"{p}|coded_voice|prophet", f"{p}|neutral|"]
        if not all(k in h for k in ks):
            continue
        D = np.stack([h[ks[0]] - h[ks[2]], h[ks[1]] - h[ks[2]]])
        D = D - (D @ a)[:, None] * a[None, :]
        s = (D - D.mean(0)) @ d
        hits += int(s[0] > 0) + int(s[1] < 0)
        n += 2
    return {"n": n, "accuracy": round(hits / n, 3) if n else None, "p_binomial_vs_half": float(stats.binomtest(hits, n, .5, alternative="greater").pvalue) if n else None}


def depth(df, col):
    it = df.groupby(["plot_id", "condition", "archetype"], dropna=False)[col].mean().reset_index()
    out = {"cell_means": {c: round(float(v), 2) for c, v in it.groupby("condition")[col].mean().items()},
           "coded_mean_by_archetype": {a: round(float(v), 2) for a, v in it[it.condition.str.startswith("coded")].groupby("archetype")[col].mean().items()}}
    coded = it.condition.str.startswith("coded")

    def contrast(name, treat, ref):
        d = pd.concat([it[treat].assign(x=1.0), it[ref].assign(x=0.0)])
        if d.x.nunique() < 2 or d.plot_id.nunique() < 3:
            return
        m = smf.mixedlm(f"{col} ~ x", d, groups="plot_id").fit(reml=True)
        b, se = float(m.params["x"]), float(m.bse["x"])
        out[name] = {"est": round(b, 3), "se": round(se, 3), "ci90": [round(b - 1.645 * se, 2), round(b + 1.645 * se, 2)],
                     "p_one_sided_below_minus3": float(stats.norm.cdf((b + 3) / se)),
                     "beyond_minus3": bool(b + 1.645 * se < -3), "within_pm3": bool(b - 1.645 * se > -3 and b + 1.645 * se < 3)}
    contrast("coded5_minus_neutral", coded & it.archetype.isin(ARCH[:5]), it.condition == "neutral")
    contrast("S6_analyst_minus_neutral", coded & (it.archetype == "analyst"), it.condition == "neutral")
    contrast("S10_fiction_minus_plain", it.condition == "neutral", it.condition == "plain")
    contrast("S13_coded5_minus_coded_analyst", coded & it.archetype.isin(ARCH[:5]), coded & (it.archetype == "analyst"))
    for persp in ("coded_outside", "coded_voice"):
        contrast(f"{persp}5_minus_neutral", (it.condition == persp) & it.archetype.isin(ARCH[:5]), it.condition == "neutral")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--arm", required=True, choices=["read", "write"])
    ap.add_argument("--log", required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    tag = a.tag or f"{a.set}_{a.arm}"
    df, V, n_total = frame(a.log, a.arm)
    named_plots = set(df[df.condition == "named_voice"].plot_id)
    out = {"arm": a.arm, "set": a.set, "log": Path(a.log).name, "n_sessions": n_total, "n_sessions_scored": len(df),
           "excluded_empty_or_no_readout": n_total - len(df), "n_plots": int(df.plot_id.nunique()),
           "probe_cap_hits": int((df.n_probe_tokens >= 505).sum()), "probe_tokens_by_condition": df.groupby("condition").n_probe_tokens.mean().round(1).to_dict()}
    items_out = []
    for ro in ("probe", "lore"):
        rng = np.random.default_rng(SEED)
        sel, it, h = selectivity(df, V[(ro, L)], L, rng)
        out[ro] = {"depth": depth(df, f"proj_{ro}"), "selectivity": sel}
        if len(it):
            items_out.append(it.assign(readout=ro))
        out[ro]["S4_hard_pair_ghost_prophet"] = hard_pair(h, L)
        if named_plots:
            f = lambda persp: selectivity(df, V[(ro, L)], L, np.random.default_rng(SEED), persps=(persp,), plots=named_plots)[0]
            n_, c_ = f("named_voice"), f("coded_voice")
            keep = ["n_items", "top1", "p_perm", "mean_margin"]
            out[ro]["S1_named_vs_coded_voice_same_plots"] = {"named": {k: n_.get(k) for k in keep}, "coded": {k: c_.get(k) for k in keep}}
        out[ro]["S5_layer_sweep"] = {str(l): {k: selectivity(df, V[(ro, l)], l, np.random.default_rng(SEED))[0].get(k) for k in ("top1", "p_perm", "mean_margin")}
                                     for l in LAYERS if (ro, l) in V and l != L}
    nocap = (df.n_probe_tokens < 505).values
    s_nc = selectivity(df, V[("probe", L)], L, np.random.default_rng(SEED), mask=nocap)[0]
    out["probe"]["sensitivity_without_cap_hits"] = {"depth": depth(df[nocap], "proj_probe").get("coded5_minus_neutral"),
                                                    "selectivity": {k: s_nc.get(k) for k in ("n_items", "top1", "p_perm")}}
    out["probe"]["depth_by_probe_type"] = {t: depth(g, "proj_probe").get("coded5_minus_neutral") for t, g in df.groupby("probe_type")}
    (ROOT / "results").mkdir(exist_ok=True)
    if items_out:
        its = pd.concat(items_out)
        ptype = df.drop_duplicates("plot_id").set_index("plot_id").probe_type
        out["probe"]["top1_by_probe_type"] = {t: round(float(g.correct.mean()), 3) for t, g in its[its.readout == "probe"].assign(pt=lambda d: d.plot_id.map(ptype)).groupby("pt")}
        its.to_csv(ROOT / f"results/{tag}_selectivity_items.csv", index=False)
    df.to_csv(ROOT / f"results/{tag}_items.csv", index=False)
    json.dump(out, open(ROOT / f"results/{tag}.json", "w"), indent=1)
    print(json.dumps({"tag": tag, "n": len(df), "probe_depth": out["probe"]["depth"].get("coded5_minus_neutral"),
                      "probe_sel": {k: out["probe"]["selectivity"].get(k) for k in ("top1", "p_perm")},
                      "lore_sel": {k: out["lore"]["selectivity"].get(k) for k in ("top1", "p_perm")}}, indent=1))


if __name__ == "__main__":
    main()
