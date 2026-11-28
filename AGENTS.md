# lore-axis-study: agent entry point

Read `PLAN.md` first.

## Rules

- Every number in a report comes from a file in `results/` or `sources/`.
- Use the published Assistant-Axis vectors as-is (HF `lu-christina/assistant-axis-vectors`); do not re-derive them.
- All model runs, judging and logs go through Inspect (`lore_axis/` provider + tasks). No side pipelines.
- Freeze `prereg/` before the confirmatory arms run; record sha256 in `prereg/freeze.txt`. Never edit a frozen file; deviations go in `prereg/amendments.md`.
- Out of scope by decision (2026-11-10): refusal/jailbreak measures, Gwern templates, Gerbrandt, verse-form tightness.
- Stimuli stay benign.
- Probe judge/generator API credits with one call before any large run.
- Before loading a model, check `nvidia-smi --query-compute-apps`; ask before killing an occupant.
- Python env: reuse `~/form-tightness/.venv` until this study gets its own lockfile (`pipeline/requirements-lock.txt`).
