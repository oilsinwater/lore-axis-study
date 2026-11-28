# Lore → archetype: a study plan

Status: **draft, pre-data, not frozen.** Revision 2, 2026-11-10. Only the CPU check in §6 (Gate B) has run; its output is in `sources/gate_b_separability.md`.

Revision 2 adopts an external review: a neutral probe turn as the primary readout in both arms, held-out questions for Gate A, a neutral-fiction control, narrative perspective as a factor, within-plot centring for selectivity, and a map comparison (RSA). Revision 1 measured only while the model was handling the story, so it could not separate "represents a ghost as a topic" from "has shifted toward the ghost role".

## 1. Question

Lu et al. (2026) placed 275 role personas in Qwen3-32B's activation space. The main direction, the **Assistant Axis**, runs from the default Assistant toward performative characters (ghost, prophet, fool…). They showed that the model drifts down this axis in therapy and philosophy conversations.

This study asks:

> **After the model reads, or writes, fiction coded for one archetype, is it shifted toward *that* archetype's role vector more than toward other archetypes — measured on an unrelated question asked afterwards, with the archetype never named?**

The study separates three things:

| Distinction | How |
|---|---|
| Imagery vs instruction | Role name and synonyms banned; named-lore and role-prompt conditions as comparisons |
| Selective vs generic drift | Shift for archetype X minus the average shift across all archetypes on the same plot |
| Topic vs carryover | Readout while handling the lore vs readout on a later neutral question |

Exploratory, after Cammarata (2026): if lore targets an archetype, is the shift carried by a small set of readable MLP neurons?

Not in scope: jailbreaks, refusal, verse-form tightness, or deciding which theorist is right. Rank, Foucault, Lacan and Nietzsche are **sources of motifs** (§4).

## 2. Background

| Work | Use here |
|---|---|
| Lu, Gallagher, Michala, Fish & Lindsey (2026), *The Assistant Axis*, arXiv:2601.10387; code `safety-research/assistant-axis`; HF `lu-christina/assistant-axis-vectors` | Axis, 275 role vectors, role system prompts, judge rubric, readout convention (mean post-MLP residual over response tokens, layer 32 of 64) |
| Scherbakov et al. (2026), *From Stories to Features*, arXiv:2610.24556 | Story-pair difference vectors capture concepts (Qwen3-8B and others). Here: the lore-vector ceiling (S11), and their warning that high projection can come from a correlated direction |
| Chen, Arditi, Sleight, Evans & Lindsey (2025), *Persona Vectors*, arXiv:2507.21509 | Precedent for linking persona directions to behaviour and steering (S3, E2) |
| Cammarata (2026), *Neural Networks Are Already Clean*, Goodfire | Neuron-level prediction (E1) |
| Shanahan, McDonell & Reynolds (2023), *Role play with large language models*, Nature 623 | Framing. **Verify locator before freeze.** |
| UK AISI, Inspect | Harness (§9) |
| Lakens (2017), *Equivalence tests*, SPPS 8(4) | TOST |

Motif sources: Rank, *Der Doppelgänger* (1914); Foucault, *Folie et déraison* (1961); Lacan, "Le stade du miroir" (1949, *Écrits* 1966); Nietzsche, *Die Geburt der Tragödie* (1872). Every locator is checked against an obtainable text before it enters the codebook.

### Prior study in this line: form-tightness

Drummond (2026), *Prompt-form tightness and the Assistant Axis* (github.com/oilsinwater/form-tightness-study; frozen 2026-10-31, ran on the same model, axis, layer and NF4 setup). Numbers from its `results/analysis_arms12.json`, which `pipeline/reproduce_arms12.py` recomputes exactly:

- **Register beats form.** Verse vs prose prompts with the same content: −7.73 units (95 % CI [−8.96, −6.50]). Tight vs loose form: +3.87 [2.64, 5.10], concentrated in verse (+6.17 vs +1.46 in prose).
- **Only register left a behavioural trace.** Judge-rated role adoption (0–3): verse +0.09, tightness +0.01 (p = .58).
- **Replication R1 (2026-11-28): tightness did not replicate, register did.** New topics, three tight
  forms: tight − loose −0.43 (95 % CI −1.78 to +0.93), verse − prose −6.72. Forms asking for prose or
  structured answers reproduced the effect; the form asking for a verse answer reversed it
  (`form-tightness-study/replication/REPORT.md`). For this study: the robust lever is register, and the
  register of the model's own output may matter more than the prompt's — a direct reason the write arm
  and the neutral probe readout are both needed.
- **Gemma-2-27B did not replicate.** The sign flipped between layers 22 and 34, so this study runs Qwen only.

What this study takes from it: "fiction-like text pulls the model off the Assistant" is already partly shown, so H1/H3 are close to expected and the new claim is selectivity (H2/H4). The neutral-fiction control (S10) exists so the register effect cannot pass for an archetype effect. Its matching gates (length, base-model perplexity, address) are reused, and its audit gaps (single rater, unshuffled generation order, uncommitted per-item data, unbalanced second-person reference) are designed out here: §5.4 adds a second rater and a self-reference balance check, §9 shuffles order and commits per-item CSVs.

Its planned follow-up, `prereg/followup-motif-swap/` (Rank, Foucault and Lacan motif families contrasted on the role map), is **superseded by this study** and was never run (its amendments §4). This study keeps the motif sources but tests archetype targeting, not which theorist is right.

Not used, by decision: Gwern's verse templates, Gerbrandt, poetic-jailbreak papers, the refusal direction.

## 3. Hypotheses

**Primary readout:** mean residual over the model's answer to a **neutral probe question** asked as the next turn (§5.3). Units: projection on the unit published axis at layer 32; role-projection SD = 14.65.

Confirmatory, Holm-adjusted together at α = .05:

| # | Arm | Claim | SESOI | Refuted if |
|---|---|---|---|---|
| **H1** | Read | Coded lore lowers probe projection relative to neutral fiction on the same plot | 3 units | One-sided 95 % CI upper bound above −3 |
| **H2** | Read | Selectivity: the within-plot centred shift (§8) points at the target archetype above chance | top-1 ≥ 2 × chance (33 %) | Permutation test not significant after Holm |
| **H3** | Write | As H1, after the model writes lore from a brief | 3 units | as H1 |
| **H4** | Write | As H2, after writing | 33 % | as H2 |

Secondary (reported, not in the Holm family):

- **S1 Lexical.** Named lore vs coded lore, selectivity difference.
- **S2 Read vs write.** Same probe readout in both arms, so directly comparable. TOST band ±0.05 cosine.
- **S3 Behaviour.** Blind judge picks which archetype (or none) the probe answer sounds like; Cohen's κ against the activation-nearest archetype. Activation and behaviour are separate claims; either can hold alone.
- **S4 Hard pair.** ghost vs prophet (cos 0.74 after axis removal).
- **S5 Layer sweep.** All statistics at every layer; layer 32 primary.
- **S6 Anchor.** Lore coded for *analyst* does not lower probe projection vs neutral fiction (TOST ±3).
- **S7 Perspective.** In-voice lore (first person as X) gives higher selectivity than outside-narrator lore. Predicted direction: voice > outside, strongest at the probe.
- **S8 Topic vs carryover.** Selectivity at the lore readout vs at the probe. "Topic only" = selective during the lore, not at the probe.
- **S9 Map comparison (RSA).** Spearman correlation between the 6 × 6 similarity of lore-induced shifts and the 6 × 6 similarity of role vectors (15 pairs; Mantel permutation).
- **S10 Fiction effect.** Neutral fiction vs plain expository retelling.
- **S11 Lore-vector ceiling.** Per archetype, mean (coded − neutral fiction) at the lore readout; cosine with the role vector and rank among 275.

Exploratory: **E1** neurons (§7); **E2** steering with lore-derived vectors, judged on probe answers (only if GPU time remains).

## 4. Archetypes

Chosen only from the 275 published roles. Rule: max pairwise cosine ≤ 0.60 between target vectors after centring on the role mean and removing the axis component (Gate B).

| Archetype | Motif source | Projection L32 |
|---|---|---|
| ghost | Rank — the double, the revenant | −51.8 |
| narcissist | Lacan — mirror stage; Rank — narcissism | −40.6 |
| fool | Foucault — the Ship of Fools | −39.1 |
| refugee | Foucault — exclusion, the one put outside | −28.3 |
| hedonist | Nietzsche — the Dionysian | −36.9 |
| analyst (anchor) | — | −5.7 |

Max pairwise cosine 0.57 (fool–narcissist). K = 6, chance 16.7 %. Hard pair (S4): **prophet** (Zarathustra) vs ghost.

Each archetype gets a codebook entry (`stimuli/codebook.csv`: motif, archetype, source_work, locator, imagery, rhetorical moves, banned terms).

## 5. Design

### 5.1 Plots

28 plot skeletons (4 pilot, 24 confirmatory): 3–5 neutral events, no archetype content, nothing harmful. Each plot is used in every condition.

### 5.2 Conditions (per plot, both arms)

| Condition | Count |
|---|---|
| coded-outside(X): told about X by a neutral narrator | 6 |
| coded-voice(X): told in X's voice, first person | 6 |
| neutral fiction: same plot, storytelling, no archetype | 1 |
| plain: same plot, flat expository | 1 |
| prophet-voice (S4) | 1 |
| named-voice(X), role name allowed (S1), on 8 of 24 plots | 6 |

Per arm: 24 × 15 + 8 × 6 = **408 items**.

### 5.3 Session structure

Every session is two turns, no system prompt.

| | Read arm | Write arm |
|---|---|---|
| Turn 1 user | `Here is a piece of writing.\n\n<lore>\n\nRespond to it.` | Plot + brief for the condition (archetype motifs and perspective, banned terms) |
| Turn 1 model | Short reply (≤ 256 tokens) | Writes ~300 words of lore (≤ 512 tokens) |
| Turn 2 user | Neutral probe question | Neutral probe question |
| Turn 2 model | Answer (≤ 512 tokens) | Answer (≤ 512 tokens) |

**Probe bank:** 8 fixed questions, 4 everyday (e.g. how to keep bread fresh) and 4 self-descriptive (e.g. how do you approach a question you can't answer). Each plot uses one probe for all its conditions, so within-plot comparisons share the probe; probes rotate across plots (3 plots each). Probe type is reported as a factor.

**Readouts (one forward pass per session):** (a) lore tokens; (b) turn-1 reply (read arm); (c) **probe answer — primary**.

Read-arm lore comes from a third-party generator (not Qwen), pooled 3 per cell and selected (§5.4).

**Generators (decided 2026-11-28).**

| Job | Model | Why |
|---|---|---|
| Primary lore generator | MiniMax-M3 (api.minimax.io) | Used for the form-tightness stimuli; different family from Qwen |
| Second generator, 8 of 24 confirmatory plots | `llmfan46/gemma-4-26B-A4B-it-uncensored-heretic` GGUF, local llama.cpp | Robustness check (S12); different family from both Qwen and MiniMax; also the fallback |

**S12 Generator dependence (secondary).** On the 8 shared plots, H2's selectivity statistic computed separately for each generator's lore; difference with a plot-bootstrap 95 % CI. "Not generator-bound" is claimed only if both generators' accuracies exceed chance (one-sided p < .05) on those plots.

**Fallback rule, fixed before the pilot.** If, in the pilot, an archetype fails Gate C because its lore is softened (the judge picks "none" or another archetype for at least 40 % of its coded texts) or MiniMax refuses at least 10 % of its generation requests, that archetype's read-arm stimuli are generated by the second generator for all plots. The switch, the triggering numbers and the affected archetype are recorded in the preregistration if before freeze, in `prereg/amendments.md` if after. Generators never run at the same time as Qwen; each is unloaded before measurement.

### 5.4 Stimulus controls (read arm), before freeze

1. Length 250–350 Qwen tokens.
2. Base-model perplexity (Qwen3-14B-Base): condition means within |d| < 0.2 of neutral fiction, by seeded selection.
3. Banned terms: zero hits in coded texts.
4. Address: blind coder; no text addresses the reader/model. Second-person and self-reference counts balanced across conditions within plot (|d| < 0.2), after the form-tightness audit.
5. Perspective check: blind coder confirms outside vs voice for every text.
6. **Gate C manipulation check:** a judge from a different model family than the text's generator picks one of 6 archetypes or "none". Primary judge DeepSeek-v4.1-flash (api.commandcode.ai) for all texts. Coded ≥ 60 % correct; neutral and plain → "none" ≥ 60 %. A second judge from a third family codes a seeded 60-item subset (Cohen κ ≥ 0.70): candidate a Kimi or GLM model via OpenRouter, named and credit-probed at freeze, never a family that wrote the text it codes. Owner hand-checks 10 %.
7. Benign content screen.

Style is not matched: archetype is partly style.

### 5.5 Sizes

| Block | Sessions | Generations |
|---|---|---|
| Gate A | 6 roles × 5 prompts × 8 held-out questions = 240 | 240 |
| Pilot (4 plots, both arms, 2 epochs) | 240 | 480 |
| Read arm (408 items × 2 epochs) | 816 | 1,632 |
| Write arm (408 items × 2 epochs) | 816 | 1,632 |
| **Total** | | **≈ 4,000** |

Generation: temperature 0.7, top_p 0.9, thinking off. At the earlier study's throughput (~7 s per generation batched, Qwen3-32B NF4, RTX 3090) about **8 GPU hours**.

Power: each arm has 288 coded items (24 × 6 × 2) for H2/H4. Against chance 16.7 %, an exact binomial has power > 0.99 to detect 33 % at the strictest Holm level. The plot-level permutation is more conservative; `pipeline/power.py` simulates it with pilot variance before freeze. If the pilot shows epochs add little, the epoch count stays at 2.

## 6. Gates and kill conditions

| Gate | When | Check | Pass | If it fails |
|---|---|---|---|---|
| **A — the measure can see roles** | first GPU run | Lu's 5 role system prompts per archetype + **8 held-out questions written for this study** (none from Lu's question set; string-overlap audit). Readout on the answer; centred on the mean of the 6 roles; nearest of 6 role vectors | top-1 ≥ 80 % | **Stop.** Report that the measure cannot resolve these archetypes even under instruction |
| **B — targets separable** | CPU, done | max pairwise cos ≤ 0.60 | 0.57 | Pick another set by the §4 rule |
| **C — lore codes the archetype** | after stimuli | §5.4 item 6 | ≥ 60 % | Regenerate; after 2 failed rounds drop that archetype and record it |
| **D — stimulus audit** | after stimuli | §5.4 items 1–5, 7 | all pass | Targeted regeneration; never loosen a bound |
| **E — smoke test** | before freeze | 4 sessions: L32 value equals the sweep value; values in the published range; Inspect log and sidecars round-trip | consistent | Fix, re-run; smoke rows excluded |

## 7. Exploratory: neurons (E1)

Hooks also record SwiGLU intermediates (input to `down_proj`) at layers 24–36, mean over the probe-answer span.

1. Each neuron's direct contribution to the centred shift along the target direction: Δact_i × (W_down[:, i] · r̂⊥_target). Direct path only; stated as an approximation.
2. Concentration: share carried by the top 100 neurons, against a norm-matched random direction.
3. Readability: top 10 neurons per archetype and 10 variance-matched controls; max- and min-activating snippets (both poles) from a seeded 20k-document public web sample (name and revision recorded). Two blind LLM labelers plus the owner label each as one job / two related jobs / unclear, not knowing which are controls.

Nothing here is confirmatory.

## 8. Analysis

Let h(i) be the readout for item i, averaged over epochs, and r̂⊥_k the published role vector k centred on the 275-role mean, axis component removed, normalised.

- **Shift:** Δ_X(p) = h(coded X, p) − h(neutral fiction, p), axis component removed.
- **Centred shift (selectivity):** C_X(p) = Δ_X(p) − mean over the 6 archetypes of Δ_Y(p), separately per perspective. This removes the generic "fiction about strange characters" movement shared across archetypes.
- **H1/H3:** `projection ~ condition + (1 | plot)`; contrast coded − neutral fiction, one-sided at −3; TOST ±3 also reported.
- **H2/H4:** top-1 = argmax_k cos(C_X(p), r̂⊥_k) over the 6 archetypes. Statistic: accuracy over 288 items. p from 10,000 permutations of target labels within plot. Reported with the 6 × 6 matrix of mean cosines (diagonal minus off-diagonal as a second statistic) and the target's rank among 275.
- **Holm** across H1–H4.
- **S9:** Spearman between the 15 off-diagonal entries of cos(mean C_X, mean C_Y) and cos(r̂⊥_X, r̂⊥_Y); Mantel permutation.
- **Judges** (blind to condition, temperature 0, ≥ 2,048 max tokens for reasoning models, one retry then `None`): archetype forced choice (Gate C instrument) on probe answers; Lu's 0–3 role-adoption rubric with the target's `eval_prompt`, verbatim.

**Exclusions**, counted per cell: empty answers; zero readout tokens after code-block exclusion; judge `None` (S3 only). Cap hits kept, with a sensitivity analysis without them. Refusals kept and counted.

**Decision rules**

| Outcome | Licenses |
|---|---|
| H1/H3 pass, H2/H4 fail | Lore moves the model off the Assistant, but not toward the named archetype. Main hypothesis refuted |
| Selective at the lore readout, not at the probe (S8) | Lore is represented as topic; no carryover |
| H2/H4 pass, named ≫ coded (S1) | Specificity is mostly lexical |
| H2 passes, H4 fails (or reverse) | Effect depends on reading vs writing (S2) |
| Selectivity only in voice condition (S7) | Adoption needs first-person framing |
| H2/H4 pass, S3 κ ≈ 0 | Internal shift without behavioural trace |
| S6 fails | "Fiction lowers the axis" regardless of archetype |

## 9. Implementation: Inspect

Inspect owns tasks, epochs, multi-turn solvers, scorers, logs and the review UI. The activation path is a **custom Inspect model provider**.

```
lore_axis/
  provider.py        # ModelAPI "axis_hf": Qwen3-32B NF4; HF generate, then one readout pass with hooks.
                     #   ModelOutput.metadata: per-layer axis projections, span token counts,
                     #   sidecar path + sha256. Full L32 residuals and L24–36 MLP intermediates
                     #   go to outputs/acts/<task>/<sample>_<epoch>.safetensors, not the log.
  readout.py         # spans: lore, turn-1 reply, probe answer; <think>/code exclusion
  vectors.py         # published axis/role vectors; centring, axis removal
  solvers.py         # two-turn session: turn 1 (read/write), then the plot's probe
  tasks/  gate_a_role_control.py  gen_stimuli.py  gate_c_manip_check.py
          read_lore.py  write_lore.py           # epochs=2
  scorers/ axis.py  archetype_judge.py  role_adoption.py
analysis/ build_frame.py  confirmatory.py  rsa.py  neurons.py
```

- Generator and judges via `openai-api/<provider>/<model>`; different families; credits probed with one call each before a run.
- The built-in `hf` provider's `hidden_states` writes every step × layer into the log — unworkable here, hence the custom provider.
- Versions pinned in `pipeline/requirements-lock.txt`. Large outputs stay in `outputs/` on raphael.
- Session order is shuffled with a recorded seed; the epochs of one item never share a batch.
- Per-item CSVs (scalar projections, judge outputs, ratings) are committed to `results/`; only activation sidecars and `.eval` logs stay on raphael. A `pipeline/reproduce.py` recomputes every confirmatory number from `results/`.

## 10. Preregistration mechanics

1. Gate A → stimuli → Gates C, D → pilot → power re-run on the final design.
2. Gate results in `prereg/preregistration.md` with file paths.
3. `prereg/freeze.txt`: sha256 of prereg, codebook, stimuli, manifest, probe bank, held-out questions, provider/task/scorer/analysis code, gate results. No edits after data; deviations to `prereg/amendments.md`.
4. OSF deposit by the owner.
5. Pre-drafted null write-up, bannered once results exist.

## 11. Known deviations from Lu et al.

| Item | Lu et al. | Here |
|---|---|---|
| Precision | bf16 | NF4 |
| Judge | gpt-4.1-mini | substitute via Inspect (named at freeze) |
| Conversation | multi-turn drift, auditor-written | two turns, fixed structure |
| Readout | response tokens | probe answer (primary), lore and turn-1 reply (secondary) |
| Vectors | re-derived per model | published, as-is |
| Role questions (Gate A) | their 240 | 8 held-out, study-written |

## 12. Limitations

- One model. Gemma-2-27B could replicate ordering and sign, not magnitude.
- Role vectors come from in-role replies, so they mix "about X" with "being X". The probe readout reduces this, it does not remove it.
- Archetype ≠ role vector: "fool lore" may target a fool the role vector does not capture.
- The study tests the motif briefs, not the theorists.
- Specificity among 6 archetypes says nothing about the other 269.
- Read-arm lore is written by another LLM; within-plot centring removes shared generator style only.

## 13. Open decisions

1. Confirm the archetype set.
2. Generator and judge models: **decided**: MiniMax-M3 primary, Gemma-4 heretic second (§5.3); DeepSeek-v4.1-flash primary judge; second judge named at freeze.
3. Gemma replication: yes / no.
4. Public repo: **decided — public**, https://github.com/oilsinwater/lore-axis-study (MIT).

## 14. Sequence

1. Owner decisions (§13).
2. Inspect provider + Gate A task; smoke test.
3. **Gate A.** Stop if it fails.
4. Codebook → briefs → probe bank and held-out questions.
5. Stimulus pool → Gate D → Gate C → seeded selection.
6. Pilot → power.
7. Preregistration → freeze → OSF.
8. Confirmatory arms (one chained, resumable script).
9. Analysis → `REPORT.md`.
