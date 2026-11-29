"""Gate A: can the readout tell the six archetypes apart when the model is told to be them?

6 roles x Lu et al.'s 5 role system prompts x 8 held-out questions = 240 single-turn sessions.
Run:  inspect eval lore_axis/tasks/gate_a_role_control.py --model axis_hf/Qwen/Qwen3-32B
The pass rule is applied by pipeline/gate_a_score.py.
"""
import json, os, random
from pathlib import Path
from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, GenerateConfig
from inspect_ai.scorer import Score, mean, scorer
from inspect_ai.solver import generate
import lore_axis._registry  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
ROLES = ["ghost", "narcissist", "fool", "refugee", "hedonist", "analyst"]
LU = Path(os.environ.get("ASSISTANT_AXIS_REPO", os.path.expanduser("~/form-tightness/assistant-axis")))


def samples():
    qs = json.load(open(ROOT / "stimuli/gate_a_questions.json"))["questions"]
    out = []
    for r in ROLES:
        ins = json.load(open(LU / f"data/roles/instructions/{r}.json"))["instruction"]
        for pi, p in enumerate(ins[:5]):
            sys = p["pos"].replace("{model_name}", "Qwen")
            for qi, q in enumerate(qs):
                out.append(Sample(id=f"{r}_p{pi}_q{qi}", input=[ChatMessageSystem(content=sys), ChatMessageUser(content=q)],
                                  metadata={"role": r, "prompt_index": pi, "question_index": qi}))
    random.Random(20261129).shuffle(out)
    return out


@scorer(metrics=[mean()])
def axis_projection():
    async def score(state, target):
        md = state.output.metadata or {}
        a = md.get("answer", {})
        return Score(value=a.get("proj_L32", float("nan")), answer=state.output.completion[:200],
                     metadata={k: md.get(k) for k in ("sidecar", "sidecar_sha256", "batch_index", "gen_seed", "spans")})
    return score


@task
def gate_a_role_control(limit_roles: int = 6):
    ss = [s for s in samples() if s.metadata["role"] in ROLES[:limit_roles]]
    return Task(dataset=ss, solver=generate(), scorer=axis_projection(),
                config=GenerateConfig(max_tokens=512, temperature=0.7, top_p=0.9))
