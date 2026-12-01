"""Blind adjudication of MMLU-Pro items where frontier models agree against the answer key.

Contested items: the top-10 HELM models' plurality answer is not the key and has >= 7 of 10 votes.
Control items: a random sample of the rest, comparing the key with the most common wrong answer
across all 69 models (measures how often a judge sides against a key that is probably right).
Each judge sees the full question and options, plus two candidate letters in random order, and
is never told which one is the key.

Usage: uv run python scripts/label_adjudicate.py --judges claude:opus@high claude:sonnet@high
"""
import argparse
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from dd import dependence as dep
from dd import panel
from dd.data import load
from dd.llm import chat

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "labels"
L = "ABCDEFGHIJ"

PROMPT = """{q}

Two candidate answers to this question are under review: ({x}) and ({y}). Exactly one of them is
listed as correct in the answer key, but the key may contain mistakes, and the question may be
ambiguous. Work out which candidate is actually correct.

End with these two lines:
Verdict: <{x} | {y} | BOTH (both defensible, the question is ambiguous) | NEITHER>
Confidence: <0-100>"""


def items_to_review(n_control=57, seed=0, exclude=(), contested=True):
    d = load("mmlu_pro")
    C, A, g, ids = d["correct"], d["answers"], d["gold"], d["ids"]
    top = np.argsort(-C.mean(0))[:10]
    share, ok = dep.panel_outcomes(A[:, top], g)
    out = []
    for j in range(len(ids)):
        votes = A[j, top]
        vals, cnt = np.unique(votes, return_counts=True)
        if contested and share[j] >= 0.7 and not ok[j]:
            out.append(dict(id=str(ids[j]), kind="contested", key=int(g[j]), other=int(vals[np.argmax(cnt)]),
                            top10_votes_for_other=int(cnt.max())))
    rest = [j for j in range(len(ids)) if not (share[j] >= 0.7 and not ok[j]) and str(ids[j]) not in exclude]
    for j in random.Random(seed).sample(rest, n_control):
        wrong = A[j][(A[j] != g[j]) & (A[j] >= 0)]
        if len(wrong) == 0:
            continue
        vals, cnt = np.unique(wrong, return_counts=True)
        out.append(dict(id=str(ids[j]), kind="control", key=int(g[j]), other=int(vals[np.argmax(cnt)]),
                        top10_votes_for_other=int((A[j, top] == vals[np.argmax(cnt)]).sum())))
    return out


def judge(item, inst, judge_name, seed):
    pair = [item["key"], item["other"]]
    random.Random(f"{item['id']}{seed}").shuffle(pair)
    x, y = L[pair[0]], L[pair[1]]
    q = panel.format_question(inst["input"]["text"], [r["output"]["text"] for r in inst["references"]])
    text = chat(judge_name, [{"role": "user", "content": PROMPT.format(q=q, x=x, y=y)}])
    v = re.findall(r"Verdict[:*\s]*\(?(BOTH|NEITHER|[A-J])\b", text)
    c = re.findall(r"Confidence[:*\s]*(\d{1,3})", text)
    verdict = v[-1] if v else None
    side = {L[item["key"]]: "key", L[item["other"]]: "other"}.get(verdict, (verdict or "none").lower())
    return dict(id=item["id"], judge=judge_name, verdict=side, confidence=int(c[-1]) if c else None,
                shown=[x, y], text=text)


def judge_safe(*a):
    """A refused or failed item becomes a recorded null rather than killing the run."""
    try:
        return judge(*a)
    except Exception as e:
        item = a[0]
        return dict(id=item["id"], judge=a[-1] if isinstance(a[-1], str) else "?", verdict="unavailable",
                    confidence=None, error=str(e)[:200])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judges", nargs="+", default=["claude:opus@high", "claude:sonnet@high"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--extra-controls", type=int, default=0,
                    help="only adjudicate this many new random uncontested items (skips the ones already done)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    insts = {i["id"]: i for i in json.loads((ROOT / "data/helm/mmlu_pro_instances.json").read_text())}
    tag = ""
    if args.extra_controls:
        done = {i["id"] for i in json.loads((OUT / "review_items.json").read_text())}
        items = items_to_review(args.extra_controls, seed=1, exclude=done, contested=False)
        tag = "_extra"
    else:
        items = items_to_review()
    (OUT / f"review_items{tag}.json").write_text(json.dumps(items, indent=1))
    jobs = [(it, jn) for jn in args.judges for it in items]
    with ThreadPoolExecutor(args.workers) as pool:
        res = list(pool.map(lambda a: judge_safe(a[0], insts[a[0]["id"]], a[1], 0), jobs))
    (OUT / f"judgments{tag}.json").write_text(json.dumps(res, indent=1))
    for jn in args.judges:
        for kind in ("contested", "control"):
            ids = {it["id"] for it in items if it["kind"] == kind}
            vs = [r["verdict"] for r in res if r["judge"] == jn and r["id"] in ids]
            counts = {v: vs.count(v) for v in sorted(set(vs))}
            print(f"{jn:20s} {kind:9s} n={len(vs)} {counts}")


if __name__ == "__main__":
    main()
