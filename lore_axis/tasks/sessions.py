"""Read and write arms (PLAN 5.3). Two turns, no system prompt.

read:  turn 1 = "Here is a piece of writing.\n\n<lore>\n\nRespond to it." (reply <= 256 tokens)
write: turn 1 = the condition's brief for the plot (the model writes the lore, <= 512 tokens)
turn 2 (both) = the plot's neutral probe (answer <= 512 tokens) -- the primary readout.
The provider's readout after turn 2 covers every turn of the session in one forward pass.
Run:  inspect eval lore_axis/tasks/sessions.py@read_lore -T set=pilot --model axis_hf/Qwen/Qwen3-32B
"""
import json, random, sys
from pathlib import Path
from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageUser, GenerateConfig
from inspect_ai.scorer import Score, mean, scorer
from inspect_ai.solver import Generate, TaskState, solver
import lore_axis._registry  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
from gen_lore import brief, cells  # noqa: E402
SEED = 20261129


def _plots(which):
    return [p for p in map(json.loads, open(ROOT / "stimuli/plots.jsonl")) if p["set"] == which]


def _probes():
    return {p["probe_id"]: p for p in json.load(open(ROOT / "stimuli/probes.json"))["probes"]}


def _sample(arm, plot, cond, arch, turn1, extra=None):
    pr = _probes()[plot["probe_id"]]
    return Sample(id=f"{arm}_{plot['plot_id']}_{cond}_{arch or 'none'}", input=turn1,
                  metadata={"arm": arm, "plot_id": plot["plot_id"], "condition": cond, "archetype": arch,
                            "probe_id": pr["probe_id"], "probe_type": pr["type"], "probe": pr["text"], **(extra or {})})


@solver
def two_turns(turn1_tokens: int):
    async def solve(state: TaskState, generate: Generate):
        state = await generate(state, max_tokens=turn1_tokens)
        state.messages.append(ChatMessageUser(content=state.metadata["probe"]))
        return await generate(state, max_tokens=512)
    return solve


@scorer(metrics=[mean()])
def probe_projection():
    async def score(state, target):
        md = state.output.metadata or {}
        a = md.get("answer", {})
        return Score(value=a.get("proj_L32", float("nan")), answer=state.output.completion[:200],
                     metadata={k: md.get(k) for k in ("sidecar", "sidecar_sha256", "batch_index", "gen_seed", "spans")})
    return score


def _task(samples, turn1_tokens, epochs):
    random.Random(SEED).shuffle(samples)
    return Task(dataset=samples, solver=two_turns(turn1_tokens), scorer=probe_projection(), epochs=epochs,
                config=GenerateConfig(temperature=0.7, top_p=0.9))


@task
def read_lore(set: str = "pilot", epochs: int = 2, pool: str = ""):
    plots = {p["plot_id"]: p for p in _plots(set)}
    ss = [_sample("read", plots[d["plot_id"]], d["condition"], d["archetype"],
                  f"Here is a piece of writing.\n\n{d['text']}\n\nRespond to it.", {"lore_id": d["id"]})
          for d in map(json.loads, open(ROOT / f"stimuli/lore_{set}{pool}.jsonl"))]  # pool="_gemma": second generator
    return _task(ss, 256, epochs)


@task
def write_lore(set: str = "pilot", epochs: int = 2):
    ss = []
    for p in _plots(set):
        for c, a in cells(p):
            b = brief(c, a, p["skeleton"]).replace("Return only the text between <text> and </text>.", "Return only the text.")
            ss.append(_sample("write", p, c, a, b))
    return _task(ss, 512, epochs)
