"""Blind adjudication of contested Omni-MATH problems: reference answer vs top-10 consensus answer.

Judges see the problem and two candidate final answers in random order, never which is the reference.
Verdicts: one candidate, SAME (the two are mathematically equal, so the grader erred), or NEITHER.
"""
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dd.llm import chat

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "labels"
PROMPT = """Problem:
{p}

Two candidate final answers are under review:
Answer 1: {a}
Answer 2: {b}

One of them is the official reference answer, which may contain a mistake. Solve the problem
carefully and decide which candidate is correct. If the two candidates are the same value written
differently, say SAME.

End with these two lines:
Verdict: <1 | 2 | SAME | NEITHER>
Confidence: <0-100>"""


def judge(item, judge_name):
    pair = [("reference", item["reference"]), ("consensus", item["consensus"])]
    random.Random(item["id"]).shuffle(pair)
    text = chat(judge_name, [{"role": "user", "content": PROMPT.format(p=item["problem"], a=pair[0][1], b=pair[1][1])}])
    v = re.findall(r"Verdict[:*\s]*(1|2|SAME|NEITHER)\b", text)
    c = re.findall(r"Confidence[:*\s]*(\d{1,3})", text)
    verdict = v[-1] if v else None
    side = pair[int(verdict) - 1][0] if verdict in ("1", "2") else (verdict or "none").lower()
    return dict(id=item["id"], judge=judge_name, verdict=side, confidence=int(c[-1]) if c else None, text=text)


def judge_safe(*a):
    """A refused or failed item becomes a recorded null rather than killing the run."""
    try:
        return judge(*a)
    except Exception as e:
        item = a[0]
        return dict(id=item["id"], judge=a[-1] if isinstance(a[-1], str) else "?", verdict="unavailable",
                    confidence=None, error=str(e)[:200])


def main(judges=("claude:opus@high", "claude:sonnet@high")):
    items = json.loads((OUT / "omni_contested.json").read_text())
    jobs = [(it, j) for j in judges for it in items]
    with ThreadPoolExecutor(2) as pool:
        res = list(pool.map(lambda a: judge_safe(*a), jobs))
    (OUT / "omni_judgments.json").write_text(json.dumps(res, indent=1))
    for j in judges:
        vs = [r["verdict"] for r in res if r["judge"] == j]
        print(j, {v: vs.count(v) for v in sorted(set(vs))})
    by = {}
    for r in res:
        by.setdefault(r["id"], set()).add(r["verdict"])
    agree = [next(iter(v)) for v in by.values() if len(v) == 1]
    print("both judges agree:", {v: agree.count(v) for v in sorted(set(agree))}, "| split:", sum(len(v) > 1 for v in by.values()))


if __name__ == "__main__":
    main()
