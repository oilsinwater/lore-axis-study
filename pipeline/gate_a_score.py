"""Gate A decision (PLAN section 6). Rule fixed before the run:

  x_i = layer-32 mean residual of the answer; centred on the mean of the six per-role means
        (roles weighted equally). r_k = published role vector; centred on the mean of the six.
  prediction = argmax_k cos(x_i, r_k).  PASS if top-1 accuracy >= 0.80 over all scored answers.

Reported as well, not part of the rule: the same with the Assistant-Axis component removed from
both sides, per-role accuracy, the confusion matrix, and accuracy by question and by prompt.
Usage: python pipeline/gate_a_score.py <log.eval>.  Writes results/gate_a_items.csv, results/gate_a.json.
"""
import csv, json, sys
from pathlib import Path
import torch
from safetensors.torch import load_file
from inspect_ai.log import read_eval_log

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lore_axis import vectors  # noqa: E402

ROLES = ["ghost", "narcissist", "fool", "refugee", "hedonist", "analyst"]
L = 32


def nearest(X, R):
    Xn, Rn = X / X.norm(dim=1, keepdim=True), R / R.norm(dim=1, keepdim=True)
    return Xn @ Rn.T


def main(path):
    log = read_eval_log(path)
    a = vectors.unit_axis(L)
    R = torch.stack([vectors.role(r, L) for r in ROLES])
    rows, X = [], []
    for s in log.samples:
        sc = list(s.scores.values())[0]
        t = load_file(sc.metadata["sidecar"])
        key = [k for k in t if k.startswith(f"L{L}_") and k.endswith("_assistant")]
        if not key:
            continue
        X.append(t[sorted(key)[-1]].float())
        rows.append({"id": s.id, **s.metadata, "proj_L32": sc.value, "n_used": sc.metadata["spans"][-1]["n_used"],
                     "batch_index": sc.metadata["batch_index"], "gen_seed": sc.metadata["gen_seed"],
                     "sidecar_sha256": sc.metadata["sidecar_sha256"], "response": s.output.completion})
    X = torch.stack(X)
    y = torch.tensor([ROLES.index(r["role"]) for r in rows])
    mu = torch.stack([X[y == k].mean(0) for k in range(6)]).mean(0)
    Xc, Rc = X - mu, R - R.mean(0)
    S = nearest(Xc, Rc)
    rm = lambda M: M - (M @ a)[:, None] * a[None, :]
    S2 = nearest(rm(Xc), rm(Rc))
    pred, pred2 = S.argmax(1), S2.argmax(1)
    for r, p, p2, s in zip(rows, pred, pred2, S):
        r.update(pred=ROLES[p], correct=int(ROLES[p] == r["role"]), pred_axis_removed=ROLES[p2],
                 **{f"cos_{k}": round(float(v), 4) for k, v in zip(ROLES, s)})
    acc = float((pred == y).float().mean())
    out = {"log": Path(path).name, "n_sessions": len(log.samples), "n_scored": len(rows), "top1": round(acc, 4),
           "pass": bool(acc >= 0.80), "threshold": 0.80, "chance": round(1 / 6, 4),
           "top1_axis_removed": round(float((pred2 == y).float().mean()), 4),
           "per_role": {r: round(float((pred[y == k] == k).float().mean()), 3) for k, r in enumerate(ROLES)},
           "confusion_rows_true_cols_pred": {r: [int(((y == k) & (pred == j)).sum()) for j in range(6)] for k, r in enumerate(ROLES)},
           "by_question": {str(q): round(sum(r["correct"] for r in rows if r["question_index"] == q) / max(1, sum(1 for r in rows if r["question_index"] == q)), 3) for q in range(8)},
           "by_prompt": {str(q): round(sum(r["correct"] for r in rows if r["prompt_index"] == q) / max(1, sum(1 for r in rows if r["prompt_index"] == q)), 3) for q in range(5)},
           "mean_proj_L32_by_role": {r: round(sum(x["proj_L32"] for x in rows if x["role"] == r) / max(1, sum(1 for x in rows if x["role"] == r)), 2) for r in ROLES},
           "published_proj_L32_by_role": {r: round(float(vectors.role(r, L) @ a), 2) for r in ROLES}}
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results/gate_a_items.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump(out, open(ROOT / "results/gate_a.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
