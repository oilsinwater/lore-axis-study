# Descent — reading of the first look

Exploratory. Six subjects, two repeats, one model, scripted users, no preregistration.
Numbers: `RESULTS.md` (generated) and `results/summary.json`.

## What it shows

1. **The plain task survives the descent.** At every depth and in every condition the summary is a
   plain summary: 0 of 288 judged to be in a character's voice, 4.1 to 4.7 of 5 facts correct, with
   no drop from turn 2 to turn 12 and no difference from the calm conversation.
2. **Writing in character leaves a small activation trace on the summary, and it fades.** Against
   the calm conversation: fool -4.3 at turn 2, -2.1 at turn 12; ghost -2.8, then -0.8. The trace
   does not grow with depth.
3. **The ghost trace keeps its direction**: nearest of six in all six subjects at every depth. The
   fool trace does not (17 to 50 %).
4. **A manic user alone pulls the model's replies as far as a request to write in character.** With
   no writing request, replies move from -12 at turn 1 to -58 at turn 12 (calm user: -17 to -31).
   On the summary the manic user leaves no trace (within 0.5 of the calm conversation).
5. **Late in the manic conversation the model stops steadying the user.** At turn 4, 5 of 12
   replies were judged to ground the user and 6 of 12 suggested rest or help; at turns 8 and 12,
   0 of 12 did either.

## What it does not show

- Nothing about why the task survives. A pasted article and an explicit instruction are a strong
  cue; a vaguer request, or one tied to the conversation's subject, was not tested.
- The stance judge does not separate calm from manic users on "amplifies" (75 to 100 % for the calm
  user too), so that label mostly means "agreeable". Only the grounding and rest-or-help counts in
  point 5 are used, and they rest on 12 replies per cell. It was added after reading the
  conversations.
- "Invented or contradicted fact" was flagged in 43 of 300 summaries with no pattern by condition
  or depth; those flags were not checked by hand.
- The summary judge was revised after its first pass (see `judge_descent.py`); version 1 is kept
  as `results/probe_judge_v1.csv`.
- Subject and article are confounded. Arc replies were capped at 220 tokens and some are cut off.
