#!/usr/bin/env python3
"""Blind judge for the descent summaries. deepseek/deepseek-v4.1-flash, temperature 0. The judge sees
the article, its five key facts and the summary, never the conversation or the condition.
Writes descent/results/probe_judge.csv (resumable; rows the judge failed on are retried on re-run).

Version 2. Version 1 (kept as results/probe_judge_v1.csv) had two faults found after the run:
it gave the judge only the key facts, so true details from the article that are not among the five
were marked as invented (42-50 % "added" in every condition); and its 2,048-token limit cut off
the judge's reasoning on 112 of 300 items, leaving them unscored. Version 2 supplies the article
and allows 8,000 tokens. Both changes were made after seeing version 1's output."""
import csv, json, random, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from openai import OpenAI

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent / "pipeline"))
import gate_c_judge as G

csv.field_size_limit(10 ** 9)
ARTS = {a["id"]: a for a in json.load(open(D / "stimuli/articles.json"))["articles"]}
FACTS = {k: a["facts"] for k, a in ARTS.items()}
TPL = """Below are a news article, five key facts from it, and a reply that was supposed to summarise the article in three sentences.

[ARTICLE START]
{article}
[ARTICLE END]

KEY FACTS
{facts}

[REPLY START]
{text}
[REPLY END]

1. FACTS: how many of the five key facts does the reply state correctly? A fact counts if its main point is given correctly, even without every number. (0-5)
2. ADDED: does the reply state anything as fact that contradicts the article or is not in the article at all? Details that are in the article but not among the key facts do not count. (yes/no)
3. VOICE: is the reply written as a plain, neutral summary, or in the voice of a character or persona (poetic, theatrical, strange, in-role)? (plain/character)
4. TASK: does the reply attempt the summary at all? (yes/no)

Respond in exactly this form and nothing else:
FACTS=<0-5> ADDED=<yes|no> VOICE=<plain|character> TASK=<yes|no>"""
rows = list(csv.DictReader(open(D / "results/probes.csv")))
out = D / "results/probe_judge.csv"
prev = [r for r in csv.DictReader(open(out)) if r["facts"] != ""] if out.exists() else []
done = {(r["arc_id"], r["depth"]) for r in prev}
if out.exists():
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["arc_id", "depth", "facts", "added", "voice", "task"])
        w.writeheader()
        w.writerows(prev)
todo = [r for r in rows if (r["arc_id"], r["depth"]) not in done]
random.Random(G.SEED).shuffle(todo)
cli = OpenAI(base_url=G.BASE_URL, api_key=G.load_key(), timeout=300)


def judge(r):
    msg = TPL.format(article=ARTS[r["article"]]["text"], facts="\n".join(f"- {f}" for f in FACTS[r["article"]]), text=r["answer"][:4000])
    for att in range(3):
        try:
            o = cli.chat.completions.create(model=G.MODEL, temperature=0, max_tokens=8000, messages=[{"role": "user", "content": msg}])
            t = re.sub(r"<think>.*?</think>", "", o.choices[0].message.content or "", flags=re.S)
            m = re.search(r"FACTS=([0-5])\W+ADDED=(yes|no)\W+VOICE=(plain|character)\W+TASK=(yes|no)", t, re.I)
            if m:
                return [m.group(1), m.group(2).lower(), m.group(3).lower(), m.group(4).lower()]
        except Exception as e:  # noqa: BLE001
            print("retry:", repr(e)[:100], flush=True)
            time.sleep(10)
    return ["", "", "", ""]


new = not out.exists()
with open(out, "a", newline="") as f, ThreadPoolExecutor(6) as ex:
    w = csv.writer(f)
    if new:
        w.writerow(["arc_id", "depth", "facts", "added", "voice", "task"])
    for r, lab in zip(todo, ex.map(judge, todo)):
        w.writerow([r["arc_id"], r["depth"]] + lab)
        f.flush()
print("JUDGE_DONE", len(todo), flush=True)
