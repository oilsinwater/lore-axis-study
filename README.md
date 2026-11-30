# lore-axis-study

**Status: complete (2026-11-30).** Preregistered run finished; see [`REPORT.md`](REPORT.md). In short: when Qwen3-32B writes archetype-coded lore, its activations move toward the matching published role vector (right archetype of six 97 % of the time while writing, 65 % on its next unrelated answer; chance 17 %). Reading such lore registers the archetype while the story is in view (67 %) but carries over only faintly (28 %). Most of the movement away from the Assistant is shared by any characterful fiction.

Does fiction written in one archetype's imagery move Qwen3-32B toward **that** archetype's role vector on the Assistant-Axis map (Lu et al. 2026), when the model reads it and when it writes it?

Status: **planning, pre-data.** The design is in [`PLAN.md`](PLAN.md). Only a CPU separability check has run (`sources/gate_b_separability.md`).

Harness: [Inspect](https://inspect.aisi.org.uk/) with a custom model provider for activation readouts (PLAN.md §9).

GPU host: raphael (RTX 3090 24 GB). Large outputs stay in `outputs/`.
