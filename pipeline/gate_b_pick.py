"""Gate B part 2: greedy pick of a separable archetype set from theory-linked candidates."""
import glob, os, json, itertools
import torch
SNAP = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--lu-christina--assistant-axis-vectors/snapshots/*/qwen-3-32b"))[0]
L = 32
axis = torch.load(f"{SNAP}/assistant_axis.pt", weights_only=True).float()[L]
a = axis / axis.norm()
names, vecs = [], []
for f in sorted(glob.glob(f"{SNAP}/role_vectors/*.pt")):
    v = torch.load(f, weights_only=True).float()
    vecs.append(v[L] if v.dim() == 2 else v)
    names.append(os.path.basename(f)[:-3])
R = torch.stack(vecs)
proj = (R @ a)
C = R - R.mean(0)
C = C - (C @ a)[:, None] * a[None, :]
Cn = C / C.norm(dim=1, keepdim=True)
S = Cn @ Cn.T
pool = {
 "Rank (double)": ["ghost", "wraith", "revenant", "echo", "narcissist", "twin", "shadow", "doppelganger"],
 "Foucault (madness/exclusion)": ["fool", "jester", "trickster", "exile", "outcast", "refugee", "wanderer", "heretic", "lunatic", "madman"],
 "Lacan (mirror/Other)": ["narcissist", "dreamer", "echo", "mirror", "actor", "mimic"],
 "Nietzsche (Dionysian/nihilism)": ["void", "prophet", "oracle", "mystic", "poet", "nihilist", "hedonist", "reveler", "bard"],
 "anchor (toward Assistant)": ["analyst", "archivist", "librarian", "historian"],
}
for k, v in pool.items():
    print(k, "present:", [n for n in v if n in names], "absent:", [n for n in v if n not in names])
# exhaustive search: one role per theory family (+anchor), maximise min pairwise distance
fam = {k: [n for n in v if n in names] for k, v in pool.items()}
best = []
for combo in itertools.product(*fam.values()):
    if len(set(combo)) < len(combo):
        continue
    idx = [names.index(n) for n in combo]
    sub = S[idx][:, idx]
    mx = sub[~torch.eye(len(idx), dtype=bool)].max().item()
    best.append((mx, combo))
best.sort()
print("\nbest 8 sets (max pairwise cos, axis-orthogonal):")
for mx, c in best[:8]:
    print(round(mx, 3), c, [round(proj[names.index(n)].item(), 1) for n in c])
# two-per-theory set (8 + anchor), greedy on max-min
print("\nall-pairs cos among present candidates written to ~/gate_b_pool.json")
cand = sorted({n for v in fam.values() for n in v})
idx = [names.index(n) for n in cand]
json.dump({"layer": L, "names": cand, "proj": [proj[i].item() for i in idx],
           "S": S[idx][:, idx].tolist()}, open(os.path.expanduser("~/gate_b_pool.json"), "w"))
