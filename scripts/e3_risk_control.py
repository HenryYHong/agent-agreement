"""E3: how much a panel can automate at a fixed risk, with the learn-then-test guarantee held fixed.

For each panel type we split the 1,000 MMLU-Pro items 50/50 many times, pick the vote-share
threshold on the calibration half with learn-then-test (risk alpha, delta 0.1), and report the
coverage and realized error on the other half. Done with the original keys and with keys
corrected by the blind judges (contested items relabeled or dropped). Pass relabel as the first
argument for the relabel-only correction (see e1_corrected.py); it writes e3_risk_control_relabel.json.
"""
import json
from pathlib import Path

import numpy as np

from dd import dependence as dep
from dd.data import load
from dd.risk_control import evaluate, ltt_threshold

import importlib.util
spec = importlib.util.spec_from_file_location("e1c", Path(__file__).with_name("e1_corrected.py"))
e1c = importlib.util.module_from_spec(spec); spec.loader.exec_module(e1c)

ROOT = Path(__file__).resolve().parent.parent
ALPHAS = (0.02, 0.05, 0.10)


def panel_signal(A, g, idx):
    share, ok = dep.panel_outcomes(A[:, idx], g)
    return share, ok


def run(A, g, keep, panels, splits=200, seed=0):
    rng = np.random.default_rng(seed)
    items = np.flatnonzero(keep)
    out = {}
    for name, idxs in panels.items():
        res = {a: {"coverage": [], "risk": [], "none": 0} for a in ALPHAS}
        for s in range(splits):
            idx = idxs[s % len(idxs)]
            share, ok = panel_signal(A[items], g[items], idx)
            perm = rng.permutation(len(items))
            cal, test = perm[: len(items) // 2], perm[len(items) // 2:]
            for a in ALPHAS:
                t = ltt_threshold(share[cal], ok[cal], a, delta=0.1)
                cov, risk = evaluate(share[test], ok[test], t)
                res[a]["coverage"].append(cov); res[a]["risk"].append(risk); res[a]["none"] += t is None
        out[name] = {str(a): dict(coverage=float(np.mean(v["coverage"])), risk=float(np.mean(v["risk"])),
                                  risk_violations=float(np.mean(np.array(v["risk"]) > a)), no_threshold=v["none"] / splits)
                     for a, v in res.items()}
    return out


def main(source="judges"):
    d = load("mmlu_pro")
    C, A, g = d["correct"], d["answers"], d["gold"]
    acc = C.mean(0)
    order = np.argsort(-acc)
    rng = np.random.default_rng(1)
    panels = {
        "top-10": [order[:10]],
        "top-3": [order[:3]],
        "random 5 of top 20": [rng.choice(order[:20], 5, replace=False) for _ in range(50)],
        "random 5 of all": [rng.choice(len(acc), 5, replace=False) for _ in range(50)],
        "best single model (always act)": None,
    }
    best = order[0]
    gold_c, keep_c, tally = e1c.corrected_labels(d, source)
    report = {"adjudication": dict(tally)}
    for label, (gg, keep) in {"original": (g, np.ones(len(g), bool)), "corrected": (gold_c, keep_c)}.items():
        P = {k: v for k, v in panels.items() if v is not None}
        report[label] = run(A, gg, keep, P)
        report[label]["best single model accuracy"] = float((A[keep, best] == gg[keep]).mean())
    suffix = "" if source == "judges" else f"_{source}"
    (ROOT / f"results/e3_risk_control{suffix}.json").write_text(json.dumps(report, indent=1))
    for label in ("original", "corrected"):
        print(f"== {label} keys (best single model acc {report[label]['best single model accuracy']:.3f})")
        for name, r in report[label].items():
            if isinstance(r, dict):
                print("  " + f"{name:20s} " + "  ".join(
                    f"a={a}: cov {v['coverage']:.2f} risk {v['risk']:.3f} viol {v['risk_violations']:.2f}" for a, v in r.items()))


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "judges")
