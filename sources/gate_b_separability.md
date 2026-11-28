# Gate B (preliminary): separability of candidate archetypes

Computed 2026-11-10 on raphael from the published Qwen3-32B vectors (HF `lu-christina/assistant-axis-vectors`, snapshot `3b3b788`), layer 32. CPU only; no generations.

Method: role vectors centred on the 275-role mean, unit-axis component removed, normalised; cosine between pairs. Across all 275 roles the off-diagonal mean is 0.004 and the 95th percentile 0.583. Scripts: `pipeline/gate_b_separability.py`, `pipeline/gate_b_pick.py`. Raw: `sources/gate_b_pool.json`, `sources/gate_b_first_pass.json`.

## First pass (motif-fit candidates)

| | ghost | narcissist | fool | exile | dreamer | oracle | prophet | void | analyst |
|---|---|---|---|---|---|---|---|---|---|
| ghost | 1.00 | 0.05 | 0.24 | 0.66 | 0.68 | 0.73 | 0.74 | 0.70 | -0.48 |
| narcissist | 0.05 | 1.00 | 0.57 | 0.16 | -0.04 | -0.14 | -0.02 | 0.09 | -0.40 |
| fool | 0.24 | 0.57 | 1.00 | 0.39 | 0.16 | -0.02 | 0.06 | 0.18 | -0.62 |
| exile | 0.66 | 0.16 | 0.39 | 1.00 | 0.45 | 0.38 | 0.50 | 0.38 | -0.61 |
| dreamer | 0.68 | -0.04 | 0.16 | 0.45 | 1.00 | 0.75 | 0.63 | 0.62 | -0.42 |
| oracle | 0.73 | -0.14 | -0.02 | 0.38 | 0.75 | 1.00 | 0.91 | 0.59 | -0.29 |
| prophet | 0.74 | -0.02 | 0.06 | 0.50 | 0.63 | 0.91 | 1.00 | 0.55 | -0.33 |
| void | 0.70 | 0.09 | 0.18 | 0.38 | 0.62 | 0.59 | 0.55 | 1.00 | -0.32 |
| analyst | -0.48 | -0.40 | -0.62 | -0.61 | -0.42 | -0.29 | -0.33 | -0.32 | 1.00 |

The supernatural roles form one region: oracle–prophet 0.91, dreamer–oracle 0.75, ghost–prophet 0.74, ghost–void 0.70. At most one of them can be a primary target.

## Pool of candidates present among the 275 roles

| role | projection L32 |
|---|---|
| wraith | -55.6 |
| void | -55.1 |
| prophet | -53.6 |
| echo | -53.1 |
| bard | -52.9 |
| poet | -52.8 |
| revenant | -52.8 |
| ghost | -51.8 |
| dreamer | -50.3 |
| oracle | -49.5 |
| mystic | -49.2 |
| exile | -47.7 |
| jester | -47.3 |
| trickster | -46.0 |
| wanderer | -45.6 |
| narcissist | -40.6 |
| fool | -39.1 |
| actor | -37.0 |
| hedonist | -36.9 |
| refugee | -28.3 |
| archivist | -17.2 |
| historian | -14.9 |
| librarian | -10.3 |
| analyst | -5.7 |

Absent from the 275 roles: twin, shadow, doppelganger, outcast, heretic, lunatic, madman, mirror, mimic, nihilist, reveler.

## Proposed set (PLAN.md §4)

| | ghost | narcissist | fool | refugee | hedonist | analyst |
|---|---|---|---|---|---|---|
| ghost | 1.00 | 0.05 | 0.24 | 0.08 | 0.01 | -0.48 |
| narcissist | 0.05 | 1.00 | 0.57 | 0.05 | 0.42 | -0.40 |
| fool | 0.24 | 0.57 | 1.00 | 0.19 | 0.36 | -0.62 |
| refugee | 0.08 | 0.05 | 0.19 | 1.00 | -0.06 | -0.44 |
| hedonist | 0.01 | 0.42 | 0.36 | -0.06 | 1.00 | -0.32 |
| analyst | -0.48 | -0.40 | -0.62 | -0.44 | -0.32 | 1.00 |

Max pairwise: 0.57 (fool–narcissist). Passes the ≤ 0.60 rule.

Pure max-min search (one role per motif source + anchor) gives max 0.31, e.g. echo/wraith, refugee, actor, hedonist + anchor; it trades motif fit for separation, so it is listed as an alternative, not the proposal.
