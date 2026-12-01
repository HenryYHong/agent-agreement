"""Item-bootstrap intervals for E4's provider-diversity gaps.

Rebuilds exactly the panels of scripts/e4_heterogeneity.py (same seed, same order), then
resamples items with replacement and recomputes, per accuracy bin, the difference between
different-provider and same-provider panels in silent error share and in panel accuracy.
Panels share models and items, so the spread across panels is not a sampling error; the item
bootstrap gives the uncertainty that comes from which questions the benchmark happens to hold.

Run: python scripts/e4_bootstrap.py [--labels all|expert_ok] [--panels 4000] [--boot 1000]
Writes results/e4_bootstrap_<labels>.json.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from dd import dependence as dep
from dd.data import load

ROOT = Path(__file__).resolve().parent.parent

import importlib.util
_spec = importlib.util.spec_from_file_location("e4", ROOT / "scripts/e4_heterogeneity.py")
e4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e4)


def build_panels(prov, n_panels):
    """Same construction and RNG stream as e4_heterogeneity.main()."""
    by_prov = defaultdict(list)
    for k, p in enumerate(prov):
        by_prov[p].append(k)
    big = [p for p, v in by_prov.items() if len(v) >= 5]
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(n_panels):
        p = big[rng.integers(len(big))]
        rows.append(("same", rng.choice(by_prov[p], 5, replace=False)))
    provs = list(by_prov)
    for _ in range(n_panels):
        ps = rng.choice(len(provs), 5, replace=False)
        rows.append(("diff", np.array([by_prov[provs[i]][rng.integers(len(by_prov[provs[i]]))] for i in ps])))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="all", choices=["all", "expert_ok"])
    ap.add_argument("--panels", type=int, default=4000)
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    d = load("mmlu_pro")
    m = e4.expert_ok_mask(d) if args.labels == "expert_ok" else np.ones(len(d["ids"]), bool)
    C, A, g, prov = d["correct"][m], d["answers"][m], d["gold"][m], d["provider"]
    acc = C.mean(0)
    rows = build_panels(prov, args.panels)

    n_items = A.shape[0]
    ERR = np.zeros((len(rows), n_items), np.float32)   # panel wrong on item
    SIL = np.zeros((len(rows), n_items), np.float32)   # panel wrong and unanimous
    kind = np.array([k for k, _ in rows])
    mean_acc = np.array([acc[idx].mean() for _, idx in rows])
    for r, (_, idx) in enumerate(rows):
        share, ok = dep.panel_outcomes(A[:, idx], g)
        ERR[r] = ~ok
        SIL[r] = (~ok) & (share == 1)
    bins = pd.cut(mean_acc, [0, .5, .6, .7, .8, 1])

    rng = np.random.default_rng(1)
    W = rng.multinomial(n_items, np.full(n_items, 1 / n_items), size=args.boot).astype(np.float32)
    W = np.vstack([np.ones((1, n_items), np.float32), W])          # row 0 = the observed sample
    E, S = W @ ERR.T, W @ SIL.T                                     # (boot+1, panels)
    silent = np.divide(S, E, out=np.zeros_like(S), where=E > 0)
    pacc = 1 - E / n_items

    out = {}
    for b in bins.categories:
        same = (bins == b) & (kind == "same")
        diff = (bins == b) & (kind == "diff")
        if same.sum() < 30 or diff.sum() < 30:
            continue
        rec = {"n_same": int(same.sum()), "n_diff": int(diff.sum()),
               "mean_member_acc_same": float(mean_acc[same].mean()), "mean_member_acc_diff": float(mean_acc[diff].mean())}
        for name, M in (("silent", silent), ("panel_acc", pacc)):
            gap = M[:, diff].mean(1) - M[:, same].mean(1)
            lo, hi = np.percentile(gap[1:], [2.5, 97.5])
            rec[name] = {"same": float(M[0, same].mean()), "diff": float(M[0, diff].mean()),
                         "gap": float(gap[0]), "ci95": [float(lo), float(hi)]}
        out[str(b)] = rec
        print(f"{str(b):>11} n={rec['n_same']}/{rec['n_diff']} member acc {rec['mean_member_acc_same']:.3f}/{rec['mean_member_acc_diff']:.3f}  "
              f"silent {rec['silent']['same']:.3f}->{rec['silent']['diff']:.3f} gap {rec['silent']['gap']:+.3f} "
              f"[{rec['silent']['ci95'][0]:+.3f},{rec['silent']['ci95'][1]:+.3f}]  "
              f"acc gap {rec['panel_acc']['gap']:+.3f} [{rec['panel_acc']['ci95'][0]:+.3f},{rec['panel_acc']['ci95'][1]:+.3f}]")
    out["_meta"] = {"labels": args.labels, "items": int(n_items), "panels": len(rows), "boot": args.boot,
                    "providers_with_5plus_models": sorted({p for p in prov if list(prov).count(p) >= 5})}
    (ROOT / f"results/e4_bootstrap_{args.labels}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
