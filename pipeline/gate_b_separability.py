"""Gate B (CPU): are candidate archetype role vectors separable once the axis component is removed?
Uses only the published Qwen3-32B vectors (lu-christina/assistant-axis-vectors)."""
import glob, json, os, sys
import torch

SNAP = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--lu-christina--assistant-axis-vectors/snapshots/*/qwen-3-32b"))[0]
L = 32
axis = torch.load(f"{SNAP}/assistant_axis.pt", weights_only=True).float()[L]
a = axis / axis.norm()
roles = {}
for f in sorted(glob.glob(f"{SNAP}/role_vectors/*.pt")):
    v = torch.load(f, weights_only=True)
    v = v.float()[L] if v.dim() == 2 else v.float()
    roles[os.path.basename(f)[:-3]] = v
names = list(roles)
R = torch.stack([roles[n] for n in names])
C = R - R.mean(0)                       # centre on the role mean
C = C - (C @ a)[:, None] * a[None, :]   # remove axis component
Cn = C / C.norm(dim=1, keepdim=True)
S = Cn @ Cn.T

cands = sys.argv[1].split(",")
missing = [c for c in cands if c not in roles]
print("missing:", missing)
cands = [c for c in cands if c in roles]
idx = [names.index(c) for c in cands]
print("n_roles", len(names), "layer", L)
print("pairwise cos (axis-orthogonal, centred):")
print("            " + " ".join(f"{c[:8]:>8}" for c in cands))
for i, c in zip(idx, cands):
    print(f"{c[:11]:>11} " + " ".join(f"{S[i, j]:8.2f}" for j in idx))
print("\nnearest 5 of 275 per candidate:")
for i, c in zip(idx, cands):
    top = torch.topk(S[i], 6).indices.tolist()[1:]
    print(c, [(names[t], round(S[i, t].item(), 2)) for t in top])
off = S[idx][:, idx][~torch.eye(len(idx), dtype=bool)]
print("\nmax off-diag", round(off.max().item(), 3), "mean", round(off.mean().item(), 3))
allo = S[~torch.eye(len(names), dtype=bool)]
print("all-275 off-diag mean", round(allo.mean().item(), 3), "95th", round(allo.quantile(0.95).item(), 3))
json.dump({"layer": L, "cands": cands, "S": S[idx][:, idx].tolist()},
          open(os.path.expanduser("~/gate_b_separability.json"), "w"))
