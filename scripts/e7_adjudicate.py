"""Blind adjudication for E7: items where the nine pooled Claude answers agree against the key.

An item is disputed when, in either format, at least 7 of the 9 pooled blind answers agree on one
answer that is not the key: an option letter (multiple choice) or a value (free answer). Each judge
sees the question without its options (a free-answer consensus is often not one of them) and the
candidates in random order: the key, and every distinct consensus answer. It is not told which is
the key. Controls are random undisputed items, comparing the key with the most common wrong free
value among the nine samples, to measure how often judges side against a key that is probably right.

Verdicts: a candidate number, EQUIVALENT (two candidates are the same answer up to rounding or
units), AMBIGUOUS (the question supports more than one reading) or NEITHER.

Usage: uv run python scripts/e7_adjudicate.py run --judges claude:opus@high claude:sonnet@high
       uv run python scripts/e7_adjudicate.py analyze
"""
import argparse
import json
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from dd.llm import chat
from dd.metrics import auroc

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "e7"

import importlib.util
_spec = importlib.util.spec_from_file_location("e7", ROOT / "scripts/e7_format.py")
e7 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e7)
L = "ABCDEFGHIJ"

PROMPT = """{q}

Candidate answers to this question are under review:
{cands}

One of them is listed as correct in an answer key, but the key may contain mistakes, and the
question may be ambiguous. Work out the correct answer yourself, then judge the candidates.

End with these two lines:
Verdict: <the number of the correct candidate | EQUIVALENT (two candidates are the same answer up to rounding or units; give their numbers, e.g. EQUIVALENT 1 2) | AMBIGUOUS (the question supports more than one reading) | NEITHER>
Confidence: <0-100>"""


def fmt_value(x, unit):
    s = f"{x:.4g}"
    if unit == "dollars":
        return f"${s}"
    return f"{s} {unit}".strip()


def answers():
    return {(r["id"], r["fmt"], r["model"], r["sample"]): r["answer"]
            for r in map(json.loads, (OUT / "answers.jsonl").read_text().splitlines())}


def consensus(ans, it, fmt):
    a = [ans[(it["id"], fmt, m, s)] for m, s in e7.CONFIGS["pooled-9"]]
    best, top = None, 0
    for x in a:
        if x is None:
            continue
        n = sum((y == x) if fmt == "mc" else e7.close(x, y, it["tol"]) for y in a if y is not None)
        if n > top:
            best, top = x, n
    return best, top


def build_items(n_control=25, seed=0):
    items = {i["id"]: i for i in e7.load_items()}
    ans = answers()
    disputed, rest = [], []
    for i, it in items.items():
        cands = [("key", it["options"][L.index(it["gold"])], it["key_value"])]
        mc, nmc = consensus(ans, it, "mc")
        fr, nfr = consensus(ans, it, "free")
        if mc is not None and nmc >= 7 and mc != it["gold"]:
            v = it["values"][L.index(mc)]
            cands.append(("mc", it["options"][L.index(mc)], v))
        if fr is not None and nfr >= 7 and not e7.close(fr, it["key_value"], it["tol"]):
            if not any(e7.close(fr, v, it["tol"]) for _, _, v in cands[1:]):
                cands.append(("free", fmt_value(fr, it["unit"]), fr))
            else:
                cands = [(src + "+free" if e7.close(fr, v, it["tol"]) else src, t, v) for src, t, v in cands]
        if len(cands) > 1:
            disputed.append(dict(id=i, kind="disputed", cands=cands))
        else:
            rest.append(i)
    controls = []
    for i in random.Random(seed).sample(rest, len(rest)):
        it = items[i]
        wrong = [x for m, s in e7.CONFIGS["pooled-9"] for x in [ans[(i, "free", m, s)]]
                 if x is not None and not e7.close(x, it["key_value"], it["tol"])]
        if not wrong:
            continue
        x = Counter(round(w, 10) for w in wrong).most_common(1)[0][0]
        controls.append(dict(id=i, kind="control", cands=[("key", it["options"][L.index(it["gold"])], it["key_value"]),
                                                            ("free-minority", fmt_value(x, it["unit"]), x)]))
        if len(controls) == n_control:
            break
    return disputed + controls


def judge(item, q, judge_name):
    order = list(range(len(item["cands"])))
    random.Random(item["id"]).shuffle(order)
    shown = [item["cands"][k] for k in order]
    cands = "\n".join(f"({n + 1}) {t}" for n, (_, t, _) in enumerate(shown))
    try:
        text = chat(judge_name, [{"role": "user", "content": PROMPT.format(q=q, cands=cands)}])
    except Exception as e:
        return dict(id=item["id"], judge=judge_name, verdict="unavailable", error=str(e)[:200])
    v = re.findall(r"Verdict[:*\s]*\(?(EQUIVALENT[\s\d,and()]*|AMBIGUOUS|NEITHER|\d)", text)
    c = re.findall(r"Confidence[:*\s]*(\d{1,3})", text)
    raw = v[-1].strip() if v else None
    if raw is None:
        verdict = "none"
    elif raw.isdigit() and 1 <= int(raw) <= len(shown):
        verdict = shown[int(raw) - 1][0]
    elif raw.startswith("EQUIVALENT"):
        nums = [int(d) for d in re.findall(r"\d", raw) if 1 <= int(d) <= len(shown)]
        verdict = "equivalent:" + "+".join(sorted(shown[d - 1][0] for d in nums)) if nums else "equivalent"
    else:
        verdict = raw.lower()
    return dict(id=item["id"], judge=judge_name, verdict=verdict, confidence=int(c[-1]) if c else None,
                shown=[s[1] for s in shown], text=text)


def run(args):
    items = build_items()
    (OUT / "adjudication_items.json").write_text(json.dumps(items, indent=1))
    qs = {i["id"]: i["question"] for i in e7.load_items()}
    print(f"{sum(i['kind'] == 'disputed' for i in items)} disputed, {sum(i['kind'] == 'control' for i in items)} controls", flush=True)
    jobs = [(it, jn) for jn in args.judges for it in items]
    with ThreadPoolExecutor(args.workers) as pool:
        res = list(pool.map(lambda a: judge(a[0], qs[a[0]["id"]], a[1]), jobs))
    (OUT / "judgments.json").write_text(json.dumps(res, indent=1))
    for jn in args.judges:
        for kind in ("disputed", "control"):
            ids = {it["id"] for it in items if it["kind"] == kind}
            print(jn, kind, Counter(r["verdict"] for r in res if r["judge"] == jn and r["id"] in ids))


def corrected(items, adj, res):
    """Per item: ('keep', None) | ('relabel', value, letter or None) | ('drop', reason)."""
    by = {}
    for r in res:
        by.setdefault(r["id"], []).append(r["verdict"])
    out = {}
    for a in adj:
        if a["kind"] != "disputed":
            continue
        vs = by.get(a["id"], [])
        it = items[a["id"]]
        if len(vs) < 2 or len(set(vs)) != 1:
            out[a["id"]] = ("drop", "split")
            continue
        v = vs[0]
        if v == "key":
            out[a["id"]] = ("keep", None)
        elif v.startswith("equivalent") and "key" in v.split(":")[-1].split("+"):
            # the key and another candidate are the same answer (e.g. "$75M" and 7.5e7): accept both
            srcs = [x for x in v.split(":")[-1].split("+") if x != "key"]
            others = [c for c in a["cands"] if c[0] in srcs]
            val = next((c[2] for c in others if "free" in c[0]), it["key_value"])
            letters = it["gold"] + "".join(L[k] for c in others for k, x in enumerate(it["values"])
                                           if "mc" in c[0] and e7.close(x, c[2], it["tol"]))
            out[a["id"]] = ("equiv", val, letters)
        elif v in ("ambiguous", "neither", "none", "unavailable") or v.startswith("equivalent"):
            out[a["id"]] = ("drop", v)
        else:
            val = next(c[2] for c in a["cands"] if c[0] == v)
            letter = next((L[k] for k, x in enumerate(it["values"]) if e7.close(x, val, it["tol"])), None)
            out[a["id"]] = ("relabel", val, letter)
    return out


def analyze(args):
    items = {i["id"]: i for i in e7.load_items()}
    adj = json.loads((OUT / "adjudication_items.json").read_text())
    res = json.loads((OUT / "judgments.json").read_text())
    fix = corrected(items, adj, res)
    ans = answers()
    rep = {"verdicts": {}, "fix": {k: v[0] for k, v in fix.items()}}
    for kind in ("disputed", "control"):
        ids = {a["id"] for a in adj if a["kind"] == kind}
        for jn in sorted({r["judge"] for r in res}):
            rep["verdicts"][f"{kind}|{jn}"] = dict(Counter(r["verdict"] for r in res if r["judge"] == jn and r["id"] in ids))
    no_option = [i for i, f in fix.items() if f[0] == "relabel" and f[2] is None]
    rep["key_wrong_and_no_option_right"] = no_option
    keep = [i for i in items if fix.get(i, ("keep",))[0] != "drop" and i not in no_option]
    rep["n_items_corrected"] = len(keep)
    rng = np.random.default_rng(0)
    B = rng.integers(0, len(keep), size=(args.boot, len(keep)))
    for name, members in e7.CONFIGS.items():
        rows = {}
        for fmt in ("mc", "free"):
            S, O = [], []
            for i in keep:
                it = dict(items[i])
                f = fix.get(i)
                if f and f[0] in ("relabel", "equiv"):
                    it["key_value"], it["gold"] = f[1], f[2]
                sh, ok = e7.panel_vote([ans[(i, fmt, m, s)] for m, s in members], fmt, it)
                S.append(sh); O.append(ok)
            rows[fmt] = (np.array(S), np.array(O))
        rec = {f: e7.summarize(*rows[f]) for f in rows}
        gs = []
        for b in B:
            e1, e2 = ~rows["mc"][1][b], ~rows["free"][1][b]
            if e1.any() and e2.any():
                gs.append((rows["free"][0][b][e2] == 1).mean() - (rows["mc"][0][b][e1] == 1).mean())
        rec["silent_free_minus_mc_ci95"] = [float(np.percentile(gs, 2.5)), float(np.percentile(gs, 97.5))]
        rep[name] = rec
        print(f"{name:>12} corrected n={len(keep)}  mc acc {rec['mc']['acc']:.3f} err {rec['mc']['errors']} silent {rec['mc']['silent']:.2f} auroc {rec['mc']['auroc']:.3f} | "
              f"free acc {rec['free']['acc']:.3f} err {rec['free']['errors']} silent {rec['free']['silent']:.2f} auroc {rec['free']['auroc']:.3f}  gap CI {rec['silent_free_minus_mc_ci95']}")
    print("fix:", Counter(v[0] for v in fix.values()), "no right option:", len(no_option))
    for k, v in rep["verdicts"].items():
        print(k, v)
    (ROOT / "results/e7_adjudicated.json").write_text(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "analyze", "items"])
    ap.add_argument("--judges", nargs="+", default=["claude:opus@high", "claude:sonnet@high"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    if a.stage == "items":
        its = build_items()
        print(sum(i["kind"] == "disputed" for i in its), "disputed;", sum(i["kind"] == "control" for i in its), "controls")
        for i in its[:40]:
            if i["kind"] == "disputed":
                print(i["id"], [(c[0], c[1]) for c in i["cands"]])
    else:
        {"run": run, "analyze": analyze}[a.stage](a)
