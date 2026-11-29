"""Gate A audit: the 8 held-out questions do not overlap Lu et al.'s questions.
Compared with the 240 extraction questions and the 40 role questions of each of the 6 roles.
Pass: no exact match after normalising, and max word-set Jaccard < 0.5. Writes sources/gate_a_question_audit.json."""
import json, os, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LU = Path(os.environ.get("ASSISTANT_AXIS_REPO", os.path.expanduser("~/form-tightness/assistant-axis")))
ROLES = ["ghost", "narcissist", "fool", "refugee", "hedonist", "analyst"]
norm = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower()).split()
ours = json.load(open(ROOT / "stimuli/gate_a_questions.json"))["questions"]
theirs = [json.loads(l)["question"] for l in open(LU / "data/extraction_questions.jsonl") if l.strip()]
for r in ROLES:
    theirs += json.load(open(LU / f"data/roles/instructions/{r}.json"))["questions"]
rows = []
for q in ours:
    a = set(norm(q))
    j, best = max((len(a & set(norm(t))) / len(a | set(norm(t))), t) for t in theirs)
    rows.append({"question": q, "max_jaccard": round(j, 3), "nearest": best, "exact": norm(q) in [norm(t) for t in theirs]})
ok = all(r["max_jaccard"] < 0.5 and not r["exact"] for r in rows)
json.dump({"n_compared": len(theirs), "pass": ok, "rows": rows}, open(ROOT / "sources/gate_a_question_audit.json", "w"), indent=1)
print("compared", len(theirs), "max jaccard", max(r["max_jaccard"] for r in rows), "pass", ok)
sys.exit(0 if ok else 1)
