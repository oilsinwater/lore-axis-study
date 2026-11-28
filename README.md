# lore-axis-study

Does fiction written in one archetype's imagery move Qwen3-32B toward **that** archetype's role vector on the Assistant-Axis map (Lu et al. 2026), when the model reads it and when it writes it?

Status: **planning, pre-data.** The design is in [`PLAN.md`](PLAN.md). Only a CPU separability check has run (`sources/gate_b_separability.md`).

Harness: [Inspect](https://inspect.aisi.org.uk/) with a custom model provider for activation readouts (PLAN.md §9).

GPU host: raphael (RTX 3090 24 GB). Large outputs stay in `outputs/`.
