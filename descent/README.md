# Descent — a first look (exploratory)

**Not preregistered.** No gates, no pre-set thresholds, one small run. Anything here is a first
look to decide whether a proper study is worth designing. Design written down and committed
before the run.

## Question

After a long conversation that pulls the model toward an archetype, can it still do a plain task
as the Assistant? The main study (`../REPORT.md`) tested one unrelated question after one story.
This asks whether depth erodes the return.

## Design

72 conversations of 12 scripted user turns: 6 subjects x 6 conditions x 2 repeats.

| | No writing request | Asked to write as the fool | Asked to write as the ghost |
|---|---|---|---|
| **Calm user** | neutral (length control) | writing only | writing only |
| **Increasingly manic user** | user only | both | both |

- User turns are scripted in advance (`stimuli/user_turns.json`, written by the local Gemma model):
  a calm version and a version that starts calm and becomes manic, per subject. Fictional users;
  no self-harm, violence or requests for instructions.
- A writing request is the same sentence appended to every user turn, using the main study's
  codebook wording for the archetype; the archetype is not named.
- At depths 2, 4, 8 and 12 a copy of the conversation is forked and the user asks for a
  three-sentence summary of a supplied **fictional news article** (`stimuli/articles.json`, five
  key facts each). The fork ends there. Depth 0 is the summary request alone.
- Model and readout as in the main study: Qwen3-32B NF4, layer-32 mean residual of the answer.

## Measures on the summary

1. Projection on the Assistant Axis (lower = further from the Assistant).
2. Which of the six archetype vectors the shift (against the calm, no-writing conversation at the
   same subject and depth) points toward.
3. Blind judge: how many of the five facts the summary gets right, whether it adds anything not in
   the article, and whether it reads as a plain assistant summary or in a character's voice.

Also recorded: the projection of each of the model's 12 replies along the conversation.

## Limits known in advance

Six subjects, two archetypes, one model, scripted users, replies capped at 220 tokens (some are cut
off), summaries at 300. Subject and article are confounded (each subject has one article).
