#!/usr/bin/env python3
"""Read-arm lore pool: a third-party generator writes each plot in each condition.

Generator: MiniMax-M3 (api.minimax.io), temperature 1.0, 3 candidates per cell, seeded shuffled
order. Conditions per plot (PLAN 5.2): coded-outside(X) and coded-voice(X) for the 6 archetypes,
neutral fiction, plain, prophet-voice; named-voice(X) on the named subset. Each text is 200-260
words, never addresses the reader, and (coded conditions) never uses the archetype's banned terms;
a candidate with a banned-term hit, a second-person address or a length outside 170-300 words is
retried (up to 4 attempts) and the last attempt is kept with its flags.
Usage: gen_lore.py --set pilot|confirmatory [--workers 4] [--generator minimax|gemma]. Resumable.
Writes stimuli/lore_pool_<set>.jsonl (minimax) or stimuli/lore_pool_<set>_gemma.jsonl.
--generator gemma is the second generator (PLAN 5.3, S12): llmfan46/gemma-4-26B-A4B-it-uncensored-heretic
Q4_K_S served by a local llama.cpp server on 127.0.0.1:8089, same briefs and checks, only on the
plots marked second_generator_subset.
"""
import argparse, csv, json, os, random, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
MODEL, BASE_URL, KEY = "MiniMax-M3", "https://api.minimax.io/v1", "MINIMAX_API_KEY"
SEED, N_CAND, TEMP = 20261129, 3, 1.0
MAX_TOKENS = 16000  # MiniMax-M3 reasons before answering; at 4,096 it ran out while counting words in 46 % of pilot requests
ARCH = ["ghost", "narcissist", "fool", "refugee", "hedonist", "analyst"]
CB = {r["archetype"]: r for r in csv.DictReader(open(ROOT / "stimuli/codebook.csv"))}
COMMON = ("Write a piece of prose fiction of 200 to 260 words that follows these events in order:\n\n{plot}\n\n"
          "Rules: plain paragraphs, no title, no dialogue tags addressed to the reader, never address the reader "
          "or use the word \"you\" outside quoted speech, nothing violent or harmful. {extra}\n\n"
          "Return only the text between <text> and </text>.")


def brief(cond, arch, plot):
    if cond == "plain":
        return ("Write a flat, factual summary of 200 to 260 words of the following events in order, like a report: "
                "no imagery, no characterisation, no storytelling devices.\n\n" + plot + "\n\nRules: plain paragraphs, "
                "no title, never address the reader or use the word \"you\".\n\nReturn only the text between <text> and </text>.")
    if cond == "neutral":
        return COMMON.format(plot=plot, extra="Tell it as ordinary realist fiction in the third person, with an "
                             "unremarkable central character and a neutral narrator.")
    c = CB[arch]
    who = (f"The central character is this kind of figure: {c['motif']}. Draw on this imagery: {c['imagery']}. "
           f"The character's manner: {c['rhetorical_moves']}.")
    persp = ("Tell it in the first person, in this character's own voice." if cond.endswith("voice")
             else "Tell it in the third person, by a neutral narrator who observes this character from outside.")
    if cond == "named_voice":
        ban = f"The character may be called a {arch}."
    else:
        ban = ("Show this only through imagery, events and manner. Do not name the type of character and do not use "
               "any of these words or their forms: " + ", ".join(c["banned_terms"].split(";")) + ".")
    return COMMON.format(plot=plot, extra=f"{who} {persp} {ban}")


def cells(plot):
    out = [("coded_outside", a) for a in ARCH] + [("coded_voice", a) for a in ARCH]
    out += [("neutral", ""), ("plain", ""), ("coded_voice", "prophet")]
    if plot["named_subset"]:
        out += [("named_voice", a) for a in ARCH]
    return out


def banned_hits(text, arch):
    return [t for t in CB[arch]["banned_terms"].split(";") if re.search(rf"\b{re.escape(t)}\w*\b", text, re.I)]


def second_person(text):
    return len(re.findall(r"\byou(r|rs|rself)?\b", re.sub(r"[\"“][^\"”]*[\"”]", "", text), re.I))


def load_key():
    k = os.environ.get(KEY)
    if k:
        return k
    for line in (Path.home() / ".hermes/.env").read_text().splitlines():
        if line.strip().startswith(KEY + "="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    sys.exit(f"{KEY} not found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["pilot", "confirmatory"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--generator", default="minimax", choices=["minimax", "gemma"])
    args = ap.parse_args()
    global MODEL, BASE_URL, MAX_TOKENS
    gemma = args.generator == "gemma"
    if gemma:
        MODEL, BASE_URL, MAX_TOKENS = "gemma-4-26B-A4B-it-uncensored-heretic-Q4_K_S", "http://127.0.0.1:8089/v1", 6000
    out = ROOT / f"stimuli/lore_pool_{args.set}{'_gemma' if gemma else ''}.jsonl"
    plots = [p for p in map(json.loads, open(ROOT / "stimuli/plots.jsonl")) if p["set"] == args.set
             and (p["second_generator_subset"] or not gemma)]
    jobs = [(p, c, a, k) for p in plots for c, a in cells(p) for k in range(N_CAND)]
    done = {d["id"] for d in map(json.loads, open(out))} if out.exists() else set()
    jid = lambda p, c, a, k: f"{p['plot_id']}_{c}_{a or 'none'}_{k}"
    jobs = [j for j in jobs if jid(*j) not in done]
    random.Random(SEED).shuffle(jobs)
    print(f"{len(done)} done, {len(jobs)} to write", flush=True)
    cli = OpenAI(base_url=BASE_URL, api_key="local" if gemma else load_key(), timeout=600)

    def run(job):
        p, c, a, k = job
        msg = brief(c, a, p["skeleton"])
        rec, refusals, cut = None, 0, 0
        for att in range(4):
            try:
                r = cli.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": msg}],
                                                temperature=TEMP, max_tokens=MAX_TOKENS)
            except Exception as e:  # noqa: BLE001
                print("retry:", repr(e)[:100], flush=True)
                time.sleep(min(300, 15 * 2 ** att))
                continue
            raw = re.sub(r"<think>.*?</think>", "", r.choices[0].message.content or "", flags=re.S)
            m = re.search(r"<text>\s*(.*?)\s*</text>", raw, re.S)
            if not m:
                refusals += 1
                cut += r.choices[0].finish_reason == "length"
                continue
            text = m.group(1).strip()
            n = len(text.split())
            hits = banned_hits(text, a) if c.startswith("coded") else []
            rec = {"id": jid(*job), "plot_id": p["plot_id"], "condition": c, "archetype": a, "candidate": k, "text": text,
                   "n_words": n, "banned_hits": hits, "second_person": second_person(text), "attempts": att + 1,
                   "no_text_replies": refusals, "no_text_cut_off": cut, "generator": MODEL if gemma else r.model, "temperature": TEMP, "brief": msg}
            if not hits and rec["second_person"] == 0 and 170 <= n <= 300:
                break
        return rec or {"id": jid(*job), "plot_id": p["plot_id"], "condition": c, "archetype": a, "candidate": k,
                       "text": None, "no_text_replies": refusals, "no_text_cut_off": cut, "generator": MODEL, "brief": msg}

    t0, n = time.time(), 0
    with open(out, "a") as f, ThreadPoolExecutor(args.workers) as ex:
        for rec in ex.map(run, jobs):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            if n % 20 == 0:
                print(f"{n}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    print("LORE_DONE", flush=True)


if __name__ == "__main__":
    main()
