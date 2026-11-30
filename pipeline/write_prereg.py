"""Write prereg/preregistration.md and prereg/freeze.txt from the gate, pilot and power files. Run from the repo root."""
import hashlib, json, glob
from datetime import datetime
from pathlib import Path

J = lambda p: json.load(open(p))
ga, gc, gg, gk = J("results/gate_a.json"), J("results/gate_c_confirmatory.json"), J("results/gate_c_confirmatory_gemma.json"), J("results/gate_c_kappa.json")
sel, pw = J("results/selection_report_confirmatory.json"), J("results/power.json")
pr, pwr = J("results/pilot_read.json"), J("results/pilot_write.json")
now = datetime.now().astimezone().isoformat(timespec="seconds")
sm, sg = sel["minimax"], sel["gemma"]
d = lambda o, ro, k: o[ro]["depth"][k]
s = lambda o, ro: o[ro]["selectivity"]
ci = lambda x: f"{x['est']:+.2f} (90 % CI {x['ci90'][0]:+.2f} to {x['ci90'][1]:+.2f})"

doc = f"""# Preregistration — lore-axis-study

Frozen {now}, after the gates and the pilot, before any confirmatory session. Hashes of every
frozen file: `prereg/freeze.txt` (check with `python3 prereg/verify_freeze.py`). The freeze is this
commit on the public repository; no external registry entry exists unless the owner files one.
`PLAN.md` (revision 2) holds the reasoning; where this file and the plan differ, this file governs
and section 7 lists the differences.

## 1. Question

Does archetype-coded lore move Qwen3-32B toward the matching published role vector, selectively
among six archetypes, and does that hold on the model's next, unrelated answer? Asked separately
for lore the model reads and lore the model writes.

## 2. Model, measurement, archetypes

Qwen/Qwen3-32B, 4-bit NF4, no system prompt, thinking off, temperature 0.7, top-p 0.9. Readout:
mean post-block residual over a turn's tokens, layer 32 (sweep 11/22/45), code spans excluded from
assistant turns; published Assistant Axis and role vectors (`lu-christina/assistant-axis-vectors`).
Targets, all from the 275 published roles: ghost, narcissist, fool, refugee, hedonist; anchor
analyst; hard pair prophet (S4). Motif sources and banned words: `stimuli/codebook.csv`.

## 3. Design

24 plots (`stimuli/plots.jsonl`, set = confirmatory). Per plot: coded-outside and coded-voice for
each of the six archetypes, neutral fiction, plain retelling, prophet-voice; named-voice for the six
on the 8 plots marked `named_subset`. 408 items per arm, 2 epochs each = 816 sessions per arm.
A session is two turns: turn 1 the model reads the lore and replies (read arm, reply <= 256 tokens)
or writes the lore from the condition's brief (write arm, <= 512 tokens); turn 2 the plot's neutral
probe question (answer <= 512 tokens). Each probe serves three plots (`stimuli/probes.json`).
Read-arm lore: MiniMax-M3, one text per cell chosen by `pipeline/select_lore.py`
(`stimuli/lore_confirmatory.jsonl`). Second generator on the 8 plots marked
`second_generator_subset`: Gemma-4 26B heretic, 110 texts (`stimuli/lore_confirmatory_gemma.jsonl`),
read arm only, 2 epochs.
Tasks: `lore_axis/tasks/sessions.py` (`write_lore`, `read_lore`), run by `pipeline/run_confirmatory.sh`.
Session order shuffled with seed 20261129.

## 4. Hypotheses and tests

Primary readout: the probe answer. Analysis code: `analysis/confirmatory.py`, `analysis/combine.py`.

| # | Arm | Claim | Test | Supported if |
|---|---|---|---|---|
| H1 | read | Coded lore (five non-anchor archetypes, both perspectives) lowers the probe projection relative to neutral fiction on the same plot by more than 3 units | `projection ~ coded + (1 | plot)` on epoch-averaged items; one-sided z against -3 | Holm p < .05 |
| H2 | read | The within-plot centred shift points at the target archetype | top-1 of six over 288 items; 10,000 within-plot label permutations | Holm p < .05 and top-1 >= 33.3 % |
| H3 | write | as H1 | as H1 | as H1 |
| H4 | write | as H2 | as H2 | as H2 |

Holm over the four p-values, alpha .05. Shift, centring and role vectors exactly as in the
docstring of `analysis/confirmatory.py`.

Secondary, reported with estimates and intervals, no family-wise claim: S1 named vs coded voice on
the named plots; S2 write minus read (plot bootstrap; equivalence band +/-0.05 on the cosine margin);
S3 blind forced-choice judge on probe answers (`pipeline/judge_probe.py`) and kappa against the
activation top-1; S4 ghost vs prophet; S5 layer sweep; S6 analyst-coded lore vs neutral fiction
(prediction: within +/-3); S7 voice minus outside; S8 lore readout vs probe readout; S9 map
comparison (Spearman over 15 pairs, exact 720-permutation Mantel); S10 neutral fiction vs plain;
S11 mean shift at the lore readout against the role vector, rank among 275; S12 generator
dependence on the shared plots; S13 (added, see 7.1) coded five vs analyst-coded lore, a contrast
matched on perplexity. Sensitivity: without probe answers that hit the 512-token cap; by probe type.

Exploratory, not frozen: E1 neurons (PLAN section 7). The SwiGLU intermediates at layers 24-36 are
saved for every span of every session; the analysis is written after the confirmatory results.

Exclusions, counted: sessions with an empty probe answer or no readout tokens. Cap hits are kept.
Decision rules: PLAN section 8, unchanged.

## 5. Gates (all passed)

| Gate | Result | File |
|---|---|---|
| A, the measure sees instructed roles | top-1 {ga['top1']:.1%} of {ga['n_scored']} (pass >= 80 %), held-out questions | `results/gate_a.json` |
| B, targets separable | max pairwise cosine 0.57 (pass <= 0.60) | `sources/gate_b_separability.md` |
| C, lore codes the archetype (DeepSeek, blind) | MiniMax: coded {gc['coded_correct']:.1%} correct, controls judged none {gc['controls_none']:.1%} (pass >= 60 % each). Gemma: coded {gg['coded_correct']:.1%}, neutral none {gg['controls_none']:.1%} | `results/gate_c_confirmatory*.json` |
| C, second judge (Gemma, 60 MiniMax texts) | kappa {gk['kappa']} (pass >= 0.70), agreement {gk['agreement']:.1%} | `results/gate_c_kappa.json` |
| D, stimulus audit | MiniMax {sm['n_valid']} of {sm['n_candidates']} candidates valid, all {sm['n_cells']} cells filled; Gemma {sg['n_selected']} of {sg['n_cells']} cells filled. Balance: see 7.1-7.2 | `results/selection_report_confirmatory.json` |
| E, smoke | 4 sessions: layer-32 value = sweep value = recomputed from the sidecar; sidecars round-trip | `logs/smoke/` (not committed) |

No archetype triggered the generator fallback.

## 6. Pilot (4 plots, 120 sessions per arm; seen before this freeze)

| | Write | Read |
|---|---|---|
| Probe: coded five - neutral | {ci(d(pwr,'probe','coded5_minus_neutral'))} | {ci(d(pr,'probe','coded5_minus_neutral'))} |
| Probe: top-1 of six (p) | {s(pwr,'probe')['top1']:.1%} ({s(pwr,'probe')['p_perm']:.4f}) | {s(pr,'probe')['top1']:.1%} ({s(pr,'probe')['p_perm']:.4f}) |
| Lore: coded five - neutral | {ci(d(pwr,'lore','coded5_minus_neutral'))} | {ci(d(pr,'lore','coded5_minus_neutral'))} |
| Lore: top-1 of six | {s(pwr,'lore')['top1']:.1%} | {s(pr,'lore')['top1']:.1%} |
| Probe: coded five - analyst-coded (S13) | {ci(d(pwr,'probe','S13_coded5_minus_coded_analyst'))} | {ci(d(pr,'probe','S13_coded5_minus_coded_analyst'))} |
| Probe: analyst-coded - neutral (S6) | {ci(d(pwr,'probe','S6_analyst_minus_neutral'))} | {ci(d(pr,'probe','S6_analyst_minus_neutral'))} |

The hypotheses, tests and thresholds in section 4 are those of PLAN revision 2, committed before
the pilot (git history). The pilot contradicts the S6 prediction; the prediction stands as written.
Pilot plots are not in the confirmatory set.

Power (`results/power.json`, strictest Holm level): selectivity, 288 items: {pw['selectivity']['true_top1_0.250']} at a true top-1 of 25 %,
{pw['selectivity']['true_top1_0.270']} at 27 %, {pw['selectivity']['true_top1_0.330']} at 33 %. Depth: read {pw['depth']['read']['power_true_-6']} at a true -6 and {pw['depth']['read']['power_true_-8']} at -8;
write {pw['depth']['write']['power_true_-8']} at -8 and {pw['depth']['write']['power_true_-11']} at -11. H1 is under-powered if the true read-arm depth is near the pilot value.

## 7. Differences from PLAN revision 2

1. **Perplexity cannot be matched between coded lore and neutral fiction.** Coded texts are far less
   predictable (selected set d = {sm['d_log_ppl_coded_vs_neutral']}), and no selection among three candidates changes that. So
   H1/H3 compare lore that differs from neutral fiction in archetype content and in how unusual the
   prose is. S13 is added as the matched contrast: the five target archetypes against analyst-coded
   lore, which has the same perplexity. H1/H3 keep their definition; a depth effect without S13 is
   read as "characterful, unusual fiction lowers the projection", not as an archetype effect.
   Selectivity (H2/H4) is centred across the six archetypes within plot, so this does not touch it.
2. **Balance among the six archetypes misses the |d| < 0.2 bound.** Selection pulls candidates
   toward the pool medians of perplexity and length; the largest remaining standardised difference
   is {sm['max_abs_d_ppl_or_tokens_among_archetypes']} (MiniMax) and {sg['max_abs_d_ppl_or_tokens_among_archetypes']} (Gemma). In raw units these are a few tokens in about 310 and about 0.1 nats.
   First-person pronoun counts differ by archetype in the voice condition (narcissist highest); that
   is part of the manipulation and is not balanced.
3. Plain retellings are shorter: token bound 220-350 instead of 250-350.
4. Second generator: Gemma writes with reasoning off (with reasoning on it produced no usable text);
   its plain retellings were all too short and are dropped; {len(sg['cells_without_valid_candidate'])} coded cells have no valid text
   ({', '.join(sg['cells_without_valid_candidate'])}), so S12's voice perspective covers 6 plots. MiniMax wrote with reasoning on.
5. Second Gate C judge is the local Gemma model (a third family, never coding Gemma text), not an
   OpenRouter model.
6. S3 uses the forced-choice judge only; Lu et al.'s 0-3 role-adoption rubric is not run. E2 (steering) is dropped.
7. Read arm: the lore readout is the whole first user turn, which includes the fixed wrapper
   sentences. The provider generates in batches of 8 (read) or 12 (write) and halves a batch that
   runs out of GPU memory; generation seeds are recorded per batch.
8. The sidecar stores turn means at all four sweep layers and the layer 24-36 SwiGLU intermediates
   for every span, not only the probe answer.
9. The lore generator's token budget was raised to 16,000 after the pilot (cut-off replies, not
   refusals). The length instruction in the briefs was not changed.
"""
Path("prereg").mkdir(exist_ok=True)
Path("prereg/preregistration.md").write_text(doc)
Path("prereg/amendments.md").write_text("# Amendments\n\nNone. Any change after the freeze is recorded here with its date and reason.\n")
Path("prereg/verify_freeze.py").write_text('''import hashlib, re, sys
bad = [l.split("  ", 1)[1].strip() for l in open("prereg/freeze.txt") if re.match(r"^[0-9a-f]{64}  ", l)
       and hashlib.sha256(open(l.split("  ", 1)[1].strip(), "rb").read()).hexdigest() != l[:64]]
print("all verify" if not bad else "MISMATCH: " + ", ".join(bad))
sys.exit(1 if bad else 0)
''')
files = ["prereg/preregistration.md", "PLAN.md", "pyproject.toml", "pipeline/requirements-lock.txt"]
files += sorted(glob.glob("lore_axis/*.py") + glob.glob("lore_axis/tasks/*.py") + glob.glob("pipeline/*.py") + glob.glob("pipeline/*.sh") + glob.glob("analysis/*.py"))
files += sorted(glob.glob("stimuli/*"))
files += sorted(f for f in glob.glob("results/*") if "confirmatory_read" not in f and "confirmatory_write" not in f and "summary" not in f)
files += ["sources/gate_b_separability.md", "sources/gate_a_question_audit.json"]
lines = [f"# lore-axis-study freeze — {now}", "# Confirmatory sessions start after this file is committed and pushed.", ""]
lines += [f"{hashlib.sha256(Path(f).read_bytes()).hexdigest()}  {f}" for f in files]
Path("prereg/freeze.txt").write_text("\n".join(lines) + "\n")
print(len(files), "files frozen")
