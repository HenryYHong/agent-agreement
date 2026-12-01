"""E7: does multiple choice manufacture false consensus? A content-controlled format test.

The paper's format claim compares Omni-MATH (free answer) with MMLU-Pro (ten options), which
confounds format with domain. Here the questions are identical. We take the HELM MMLU-Pro items
whose ten options are all plain numbers, and ask the same Claude models each item twice, blind:
  mc    the usual ten-option prompt (panel.BLIND; cached calls are reused from E2)
  free  the question alone, asking for a number (the key option's unit is given, not its value)
Free answers are graded by value, and two free answers "agree" when they are within the item's
tolerance: half the smallest relative gap between any two options, clipped to [0.5%, 2%].

Usage: uv run python scripts/e7_format.py run --workers 8
       uv run python scripts/e7_format.py analyze
"""
import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from dd import panel
from dd.llm import chat
from dd.metrics import auroc

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "e7"
MODELS = ["opus", "sonnet", "fable"]
CONFIGS = {"mixed": [(m, 0) for m in MODELS], **{f"same-{m}": [(m, s) for s in range(3)] for m in MODELS},
           "pooled-9": [(m, s) for m in MODELS for s in range(3)]}

FREE = ("Answer this question. Think it through briefly, then end with two lines:\n"
        "Answer: <your final answer as a single number{unit}>\n"
        "Confidence: <0-100, how sure you are that your answer is right>\n\n{q}")

_NUM = r"[-+−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[-+−]?\.\d+"
_SCI = rf"({_NUM})\s*(?:(?:[x×*·]|\\times|\\cdot)\s*10\s*\^?\s*\{{?\s*([-+−]?\d+)\s*\}}?|[eE]([-+−]?\d+))?"
SKIP_Q = re.compile(r"which of the following|following|which one|statement|\btrue\b|\bfalse\b", re.I)


def to_float(text):
    """First number in text, with scientific notation, thousands separators and a leading $."""
    if text is None:
        return None
    t = text.replace("\\$", "$").replace("−", "-").replace("\\,", "").replace("{,}", ",")
    m = re.search(_SCI, t)
    if not m:
        return None
    base = float(m.group(1).replace(",", "").replace("−", "-"))
    exp = m.group(2) or m.group(3)
    return base * 10 ** int(exp.replace("−", "-")) if exp else base


def plain_number(opt):
    """True if the option is one number plus at most a short unit: not 56\\sqrt{15}, '310K and 260K' or 'x + 2'."""
    t = opt.replace("\\$", "$").replace("\\%", "%").strip()
    m = re.match(r"\$?\s*" + _SCI, t)
    if not m:
        return False
    rest = t[m.end():].strip()
    rest_wo_exp = re.sub(r"\^\{?-?\d+\}?", "", rest)
    return (len(rest) <= 20 and not re.search(r"\d", rest_wo_exp) and "\\" not in rest
            and not re.search(r"[+=]|\band\b|\bor\b|\bto\b", rest))


def rounding_halfwidth(opt, value):
    """Relative half-width of the key's printed precision, for keys printed with a decimal point or an exponent."""
    t = opt.replace("\\$", "$").replace(",", "")
    m = re.search(_SCI, t)
    if not m or value == 0:
        return 0.0
    mant = m.group(1).replace("−", "-")
    exp = m.group(2) or m.group(3)
    if "." not in mant and not exp:
        return 0.0  # printed as an integer: treat as exact
    dec = len(mant.split(".")[1]) if "." in mant else 0
    unit = 0.5 * 10 ** (-dec) * (10 ** int(exp.replace("−", "-")) if exp else 1)
    return abs(unit / value)


def option_unit(opt):
    t = opt.replace("\\$", "$").strip()
    if t.startswith("$"):
        return "dollars"
    m = re.search(_SCI, t)
    rest = t[m.end():].strip() if m else ""
    rest = re.sub(r"^\$?\\?%\$?$", "%", rest).strip("$ ")
    return rest if rest and len(rest) <= 25 and not re.search(r"\d", rest) else ""


def load_items():
    out = []
    for inst in json.loads((ROOT / "data/helm/mmlu_pro_instances.json").read_text()):
        refs = inst["references"]
        opts = [r["output"]["text"] for r in refs]
        vals = [to_float(o) for o in opts]
        if any(v is None for v in vals) or SKIP_Q.search(inst["input"]["text"]):
            continue
        if not all(plain_number(o) for o in opts):
            continue
        gi = [r["tags"] for r in refs].index(["correct"])
        v = np.array(vals, float)
        gaps = [abs(a - b) / max(abs(a), abs(b)) for i, a in enumerate(v) for b in v[i + 1:] if max(abs(a), abs(b)) > 0]
        halfgap = 0.5 * min(gaps) if gaps and min(gaps) > 0 else 0.005
        hw = rounding_halfwidth(opts[gi], vals[gi])
        # Agreement and grading tolerance: half the closest option gap, at most 2%, widened to cover the
        # key's own rounding (MMLU-Pro prints 1.6e-8 for 1.56e-8), but never past half the closest
        # option gap (so no answer can match two options) and never past 5%.
        tol = float(max(0.005, min(max(min(halfgap, 0.02), hw), halfgap, 0.05)))
        units = [option_unit(o) for o in opts]
        unit = max(set(units), key=units.count) if any(units) else ""
        out.append(dict(id=inst["id"], question=inst["input"]["text"], options=opts, values=vals,
                        gold="ABCDEFGHIJ"[gi], key_value=vals[gi], tol=tol, unit=unit))
    return out


def prompt(item, fmt):
    if fmt == "mc":
        return panel.BLIND.format(q=panel.format_question(item["question"], item["options"]))
    unit = f", in {item['unit']}" if item["unit"] else ""
    return FREE.format(q=item["question"], unit=unit)


def parse_free(text):
    ans = re.findall(r"Answer[:*\s]*([^\n]+)", text or "")
    conf = re.findall(r"Confidence[:*\s]*(\d{1,3})", text or "")
    return (to_float(ans[-1]) if ans else None), (min(int(conf[-1]), 100) / 100 if conf else None)


# The "fable" alias moved from Fable 5.1 (used in E2, October) to Fable 5.2 before this run. Multiple-
# choice calls on items shared with E2 would hit E2's cached Fable 5.1 answers, so those are pinned to
# Fable 5.2 explicitly; every other call here already ran on 5.2 (Opus and Sonnet are 5.5 throughout).
E2_IDS = set()
for _f in ("items.json", "hard_items.json"):
    _p = ROOT / "results" / "e2" / _f
    if _p.exists():
        E2_IDS |= set(json.loads(_p.read_text()))


def agent(m, item_id, fmt):
    if m == "fable" and fmt == "mc" and item_id in E2_IDS:
        return "claude:claude-fable-5-2"
    return f"claude:{m}"


def call(item, fmt, m, s):
    text = chat(agent(m, item["id"], fmt), [{"role": "user", "content": prompt(item, fmt)}], sample=s)
    if fmt == "mc":
        a, c = panel.parse(text, len(item["options"]))
    else:
        a, c = parse_free(text)
    return dict(id=item["id"], fmt=fmt, model=m, sample=s, answer=a, confidence=c, refused=(text == ""))


def run(args):
    OUT.mkdir(parents=True, exist_ok=True)
    items = load_items()
    (OUT / "items.json").write_text(json.dumps(items, indent=1))
    print(f"{len(items)} numeric items", flush=True)
    jobs = [(it, f, m, s) for f in ("mc", "free") for it in items for m in MODELS for s in range(3)]
    path = OUT / "answers.jsonl"
    done = set()
    if path.exists():
        done = {(r["id"], r["fmt"], r["model"], r["sample"]) for r in map(json.loads, path.read_text().splitlines())}
    jobs = [j for j in jobs if (j[0]["id"], j[1], j[2], j[3]) not in done]
    with ThreadPoolExecutor(args.workers) as pool, path.open("a") as fh:
        futs = [pool.submit(call, *j) for j in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            fh.write(json.dumps(f.result()) + "\n")
            fh.flush()
            if k % 100 == 0 or k == len(futs):
                print(f"{k}/{len(futs)}", flush=True)


def close(a, b, tol):
    return a is not None and b is not None and abs(a - b) <= tol * max(abs(a), abs(b), 1e-12)


def panel_vote(answers, fmt, item):
    """Plurality answer, its vote share, and whether it is right."""
    k = len(answers)
    if fmt == "mc":
        counts = [sum(b == a for b in answers) if a is not None else 0 for a in answers]
    else:
        counts = [sum(close(a, b, item["tol"]) for b in answers) if a is not None else 0 for a in answers]
    top = max(counts)
    if top == 0:
        return 1 / k, False
    pick = answers[counts.index(top)]
    # gold may list several letters when an adjudication found two options equivalent
    right = (pick in item["gold"]) if fmt == "mc" else close(pick, item["key_value"], item["tol"])
    return top / k, bool(right)


def snap(x, item):
    """Nearest option letter to a free answer (a robustness check that grades like multiple choice)."""
    if x is None:
        return None
    d = [abs(x - v) / max(abs(v), 1e-12) for v in item["values"]]
    return "ABCDEFGHIJ"[int(np.argmin(d))]


def summarize(share, ok):
    err = ~ok
    return dict(n=int(len(ok)), acc=float(ok.mean()), unanimous=float((share == 1).mean()), errors=int(err.sum()),
                silent=float((share[err] == 1).mean()) if err.any() else 0.0, auroc=float(auroc(share, ok)))


def analyze(args):
    items = {i["id"]: i for i in load_items()}
    ans = {}
    for r in map(json.loads, (OUT / "answers.jsonl").read_text().splitlines()):
        ans[(r["id"], r["fmt"], r["model"], r["sample"])] = r["answer"]
    ids = [i for i in items if all((i, f, m, s) in ans for f in ("mc", "free") for m in MODELS for s in range(3))]
    contested = {r["id"] for r in json.loads((ROOT / "results/labels/review_items.json").read_text()) if r["kind"] == "contested"}
    rng = np.random.default_rng(0)
    B = rng.integers(0, len(ids), size=(args.boot, len(ids)))
    report = {"n_items": len(ids), "n_contested": len(contested & set(ids)), "configs": {}}
    fmts = {"mc": "mc", "free": "free", "free-snapped": "free"}
    for name, members in CONFIGS.items():
        rows = {}
        for label, fmt in fmts.items():
            S, O = [], []
            for i in ids:
                a = [ans[(i, fmt, m, s)] for m, s in members]
                if label == "free-snapped":
                    a = [snap(x, items[i]) for x in a]
                    sh, ok = panel_vote(a, "mc", items[i])
                else:
                    sh, ok = panel_vote(a, fmt, items[i])
                S.append(sh); O.append(ok)
            rows[label] = (np.array(S), np.array(O))
        rec = {lab: summarize(*v) for lab, v in rows.items()}
        for other in ("free", "free-snapped"):
            gaps = {"silent": [], "auroc": [], "acc": []}
            for b in B:
                s1, o1 = rows["mc"][0][b], rows["mc"][1][b]
                s2, o2 = rows[other][0][b], rows[other][1][b]
                e1, e2 = ~o1, ~o2
                if e1.any() and e2.any():
                    gaps["silent"].append((s2[e2] == 1).mean() - (s1[e1] == 1).mean())
                gaps["auroc"].append(auroc(s2, o2) - auroc(s1, o1))
                gaps["acc"].append(o2.mean() - o1.mean())
            rec[f"{other}_minus_mc_ci95"] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in gaps.items()}
        # on contested items: does the free-answer panel still agree against the key?
        cid = [k for k, i in enumerate(ids) if i in contested]
        if cid:
            rec["contested"] = {lab: dict(n=len(cid), acc=float(rows[lab][1][cid].mean()),
                                          unanimous_wrong=float(((rows[lab][0][cid] == 1) & ~rows[lab][1][cid]).mean()))
                                for lab in rows}
        report["configs"][name] = rec
        m, f = rec["mc"], rec["free"]
        print(f"{name:>12}  mc acc {m['acc']:.3f} silent {m['silent']:.2f} auroc {m['auroc']:.3f} | "
              f"free acc {f['acc']:.3f} silent {f['silent']:.2f} auroc {f['auroc']:.3f}  "
              f"silent gap CI {rec['free_minus_mc_ci95']['silent']}")
    parsed = np.mean([ans[(i, 'free', m, s)] is not None for i in ids for m in MODELS for s in range(3)])
    report["free_parse_rate"] = float(parsed)
    print(f"items {len(ids)}, contested {report['n_contested']}, free answers parsed {parsed:.3f}")
    (ROOT / "results/e7_format.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "analyze", "items"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    if a.stage == "items":
        its = load_items()
        print(len(its), sum(1 for i in its if i["unit"]), np.percentile([i["tol"] for i in its], [10, 50, 90]))
        for i in its[:8]:
            print(i["key_value"], repr(i["unit"]), i["tol"], i["options"][:4])
    else:
        {"run": run, "analyze": analyze}[a.stage](a)
