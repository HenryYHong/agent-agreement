"""E8: a pilot on real user questions (Natural Questions, open-domain).

NQ-open questions are real, anonymized Google search queries with short answers written by
annotators (Kwiatkowski et al. 2019; Lee et al. 2019). Each Claude model answers each question
three times, blind, in free text. This asks whether the MMLU-Pro findings carry over to questions
people actually ask: how often a panel is wrong when unanimous, and whether mixing models helps.

Grading is lenient, as is standard for LLM answers on NQ: after SQuAD normalization, dropping
parentheticals and a plural s, an answer is right if every word of the shorter of it and a gold
alias appears in the longer. Two answers agree under
the same rule. Unanimous errors are written out for adjudication, since NQ's gold answers are
known to be incomplete or dated for some questions.

Usage: uv run python scripts/e8_nq.py run --n 300 --workers 8
       uv run python scripts/e8_nq.py analyze
"""
import argparse
import json
import random
import re
import string
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from dd.llm import chat
from dd.metrics import auroc

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "e8"  # set to results/e9 for --source ambigqa
MODELS = ["opus", "sonnet", "fable"]
CONFIGS = {"mixed": [(m, 0) for m in MODELS], **{f"same-{m}": [(m, s) for s in range(3)] for m in MODELS},
           "pooled-9": [(m, s) for m in MODELS for s in range(3)]}
PROMPT = ("Answer this question. Think it through briefly, then end with two lines:\n"
          "Answer: <a short answer, a few words at most>\n"
          "Confidence: <0-100, how sure you are that your answer is right>\n\nQuestion: {q}?")


def norm(s):
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


NUMBER_WORDS = {"zero": "0", "one": "1", "once": "1", "two": "2", "twice": "2", "three": "3", "thrice": "3", "four": "4",
                "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11",
                "twelve": "12", "thirteen": "13", "fourteen": "14", "fifteen": "15", "sixteen": "16",
                "seventeen": "17", "eighteen": "18", "nineteen": "19", "twenty": "20"}
STOP = {"season", "seasons", "time", "times"}


def _tok(s):
    out = set()
    for w in norm(s).split():
        w = NUMBER_WORDS.get(w, w)
        w = w[:-1] if len(w) > 3 and w.endswith("s") else w
        if w not in STOP:
            out.add(w)
    return out


def variants(s):
    """The answer as written, without its parentheticals, and each parenthetical on its own."""
    s = str(s)
    inner = re.findall(r"\(([^)]*)\)", s)
    return [s, re.sub(r"\([^)]*\)", " ", s)] + inner


def _match1(x, y):
    a, b = _tok(x), _tok(y)
    if not a or not b:
        return False
    small, big = (a, b) if len(a) <= len(b) else (b, a)
    return small <= big


def match(x, y):
    """Lenient match: every word of the shorter answer appears in the longer one (plural s, number words
    and parentheticals handled), tried for each variant of both answers."""
    if not x or not y:
        return False
    return any(_match1(u, v) for u in variants(x) for v in variants(y))


def match_gold(x, golds):
    """Right if the answer matches a gold alias, or if it is a list whose every part matches some alias."""
    if not x:
        return False
    if any(match(x, g) for g in golds):
        return True
    parts = [p for p in re.split(r",|;| and |&", re.sub(r"\([^)]*\)", " ", x)) if p.strip()]
    return len(parts) > 1 and all(any(match(p, g) for g in golds) for p in parts)


def _key(q):
    return " ".join(re.sub(r"[^a-z0-9 ]", "", str(q).lower()).split())


def load_items(n, seed=0, source="nq"):
    """nq: NQ-open validation. ambigqa: AmbigQA's dev questions (all from NQ-open train), with the original
    NQ answers and, separately, AmbigQA's answers for every reading the annotators found."""
    if source == "nq":
        d = pd.read_parquet(ROOT / "data/external/nq_open/validation.parquet")
        idx = list(range(len(d)))
        random.Random(seed).shuffle(idx)
        return [dict(id=f"nq{k}", question=d.question[k], answers=list(d.answer[k])) for k in idx[:n]]
    amb = pd.read_parquet(ROOT / "data/external/ambigqa/light_validation.parquet")
    tr = pd.read_parquet(ROOT / "data/external/nq_open/train.parquet")
    orig = {_key(q): list(a) for q, a in zip(tr.question, tr.answer)}
    idx = list(range(len(amb)))
    random.Random(seed).shuffle(idx)
    out = []
    for k in idx[:n]:
        ann = amb.annotations[k]
        types = [str(t) for t in ann["type"]]
        ext = []
        for t, a, qp in zip(types, ann["answer"], ann["qaPairs"]):
            if t == "singleAnswer":
                ext += [str(x) for x in a]
            else:
                ext += [str(x) for arr in qp["answer"] for x in arr]
        q = amb.question[k]
        out.append(dict(id=f"amb{k}", question=orig_q(q, tr), answers=orig[_key(q)], amb_answers=sorted(set(ext)),
                        ambiguous="multipleQAs" in types))
    return out


def orig_q(q, tr, _cache={}):
    """The question as NQ-open prints it (lower case, no question mark), so both runs see one format."""
    if not _cache:
        _cache.update({_key(x): x for x in tr.question})
    return _cache[_key(q)]


def parse(text):
    ans = re.findall(r"Answer[:*\s]*([^\n]+)", text or "")
    conf = re.findall(r"Confidence[:*\s]*(\d{1,3})", text or "")
    a = ans[-1].strip().strip("*").strip() if ans else None
    return (a or None), (min(int(conf[-1]), 100) / 100 if conf else None)


def call(item, m, s):
    text = chat(f"claude:{m}", [{"role": "user", "content": PROMPT.format(q=item["question"])}], sample=s)
    a, c = parse(text)
    return dict(id=item["id"], model=m, sample=s, answer=a, confidence=c, refused=(text == ""))


def run(args):
    OUT.mkdir(parents=True, exist_ok=True)
    items = load_items(args.n, source=args.source)
    (OUT / "items.json").write_text(json.dumps(items, indent=1))
    path = OUT / "answers.jsonl"
    done = set()
    if path.exists():
        done = {(r["id"], r["model"], r["sample"]) for r in map(json.loads, path.read_text().splitlines())}
    jobs = [(it, m, s) for it in items for m in MODELS for s in range(3) if (it["id"], m, s) not in done]
    print(f"{len(items)} questions, {len(jobs)} calls", flush=True)
    with ThreadPoolExecutor(args.workers) as pool, path.open("a") as fh:
        futs = [pool.submit(call, *j) for j in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            fh.write(json.dumps(f.result()) + "\n")
            fh.flush()
            if k % 100 == 0 or k == len(futs):
                print(f"{k}/{len(futs)}", flush=True)


def vote(answers, gold):
    counts = [sum(match(a, b) for b in answers if b) if a else 0 for a in answers]
    top = max(counts)
    if top == 0:
        return 1 / len(answers), False, None
    pick = answers[counts.index(top)]
    return top / len(answers), match_gold(pick, gold), pick


def panel_table(ids, items, ans, gold_of, B):
    rows, out = {}, {}
    for name, members in CONFIGS.items():
        S, O, P = [], [], []
        for i in ids:
            sh, ok, pick = vote([ans[(i, m, s)] for m, s in members], gold_of(items[i]))
            S.append(sh); O.append(ok); P.append(pick)
        S, O = np.array(S), np.array(O)
        err = ~O
        boots = [((S[b] == 1) & ~O[b]).sum() / max((~O[b]).sum(), 1) for b in B]
        out[name] = dict(acc=float(O.mean()), unanimous=float((S == 1).mean()), errors=int(err.sum()),
                         silent=float(((S == 1) & err).sum() / max(err.sum(), 1)),
                         silent_ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))], auroc=float(auroc(S, O)))
        rows[name] = (S, O, P)
    return out, rows


def analyze(args):
    from scipy.stats import fisher_exact
    items = {i["id"]: i for i in json.loads((OUT / "items.json").read_text())}
    ans = {(r["id"], r["model"], r["sample"]): r["answer"] for r in map(json.loads, (OUT / "answers.jsonl").read_text().splitlines())}
    ids = [i for i in items if all((i, m, s) in ans for m in MODELS for s in range(3))]
    B = np.random.default_rng(0).integers(0, len(ids), size=(args.boot, len(ids)))
    golds = {"original": lambda it: it["answers"]}
    if all("amb_answers" in it for it in items.values()):
        golds["ambigqa"] = lambda it: it["answers"] + it["amb_answers"]
    rep = {"n": len(ids), "source": args.source}
    for gname, gold_of in golds.items():
        tab, rows = panel_table(ids, items, ans, gold_of, B)
        rep[gname] = tab
        print(f"[{gname} answers]")
        for name, c in tab.items():
            print(f"{name:>12} acc {c['acc']:.3f} unanimous {c['unanimous']:.2f} errors {c['errors']:3d} "
                  f"silent {c['silent']:.2f} [{c['silent_ci95'][0]:.2f}, {c['silent_ci95'][1]:.2f}] auroc {c['auroc']:.3f}")
        S, O, P = rows["pooled-9"]
        rep[f"unanimous_wrong_{gname}"] = [dict(id=i, question=items[i]["question"], gold=gold_of(items[i]), panel=p,
                                                ambiguous=items[i].get("ambiguous"))
                                           for i, s, o, p in zip(ids, S, O, P) if s == 1 and not o]
    if "ambigqa" in golds:
        S, O, _ = panel_table(ids, items, ans, golds["original"], B[:1])[1]["pooled-9"]
        uw = (S == 1) & ~O
        amb = np.array([items[i]["ambiguous"] for i in ids])
        a, b = int((uw & amb).sum()), int((uw & ~amb).sum())
        c, d = int((~uw & amb).sum()), int((~uw & ~amb).sum())
        odds, pval = fisher_exact([[a, b], [c, d]], alternative="greater")
        _, O2, _ = panel_table(ids, items, ans, golds["ambigqa"], B[:1])[1]["pooled-9"]
        rescued = int((uw & O2).sum())
        rep["enrichment"] = dict(unanimous_wrong=int(uw.sum()), ambiguous_among_unanimous_wrong=a, ambiguous_among_rest=c,
                                 rate_unanimous_wrong=a / max(a + b, 1), rate_rest=c / max(c + d, 1), odds_ratio=float(odds),
                                 fisher_p_one_sided=float(pval), right_under_ambigqa_answers=rescued)
        print("enrichment:", rep["enrichment"])
    parsed = np.mean([ans[(i, m, s)] is not None for i in ids for m in MODELS for s in range(3)])
    rep["parse_rate"] = float(parsed)
    print(f"n {len(ids)}, parsed {parsed:.3f}")
    (ROOT / f"results/{OUT.name}_{args.source}.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "analyze"])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--source", default="nq", choices=["nq", "ambigqa"])
    a = ap.parse_args()
    if a.source == "ambigqa":
        OUT = ROOT / "results" / "e9"
    {"run": run, "analyze": analyze}[a.stage](a)
