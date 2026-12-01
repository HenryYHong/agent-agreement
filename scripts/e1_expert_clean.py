"""Dependence vs capability on MMLU-Pro items that MMLU-Redux experts verified as correctly keyed.

No LLM judges are involved: the item filter comes from human expert annotations released by
Gema et al. This is the circularity-free version of the capability trend.
"""
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from dd import dependence as dep
from dd.data import load
from dd.metrics import auroc

ROOT = Path(__file__).resolve().parent.parent
BINS = [(0, .55), (.55, .7), (.7, .8), (.8, 1.01)]
norm = lambda s: re.sub(r"\W+", " ", str(s).lower()).strip()


def redux_labels():
    red = pd.concat([pd.read_parquet(f) for f in glob.glob(str(ROOT / "data/external/redux/*.parquet"))])
    red["k"] = red["question"].map(lambda s: norm(s)[:150])
    return red.drop_duplicates("k").set_index("k")["error_type"].to_dict()


def pair_table(C, A, acc):
    rows = []
    for i in range(C.shape[1]):
        for j in range(i + 1, C.shape[1]):
            bw = ~C[:, i] & ~C[:, j]
            if bw.sum() < 5:
                continue
            rows.append(((acc[i] + acc[j]) / 2, dep.tetrachoric(C[:, i], C[:, j]),
                         ((A[:, i] == A[:, j]) & bw).sum() / bw.sum()))
    return np.array(rows)


def binned(P):
    out = []
    for lo, hi in BINS:
        s = (P[:, 0] >= lo) & (P[:, 0] < hi)
        if s.sum() >= 5:
            out.append(dict(bin=[lo, min(hi, 1)], n=int(s.sum()), mean_acc=float(P[s, 0].mean()),
                            rho=float(P[s, 1].mean()), same_wrong=float(P[s, 2].mean())))
    return out


def main():
    d = load("mmlu_pro")
    C, A, g, ids = d["correct"], d["answers"], d["gold"], d["ids"]
    insts = {i["id"]: i for i in json.loads((ROOT / "data/helm/mmlu_pro_instances.json").read_text())}
    lab = redux_labels()
    etype = np.array([lab.get(norm(insts[str(i)]["input"]["text"])[:150], "unmatched") for i in ids])
    masks = {"all items": np.ones(len(ids), bool),
             "Redux-matched": etype != "unmatched",
             "Redux expert-verified ok": etype == "ok"}
    acc_all = C.mean(0)
    report = {}
    for name, m in masks.items():
        acc = C[m].mean(0)
        P = pair_table(C[m], A[m], acc)
        top = np.argsort(-acc)[:10]
        share, ok = dep.panel_outcomes(A[m][:, top], g[m])
        report[name] = dict(n_items=int(m.sum()), binned=binned(P),
                            top10=dict(accuracy=float(ok.mean()), unanimous=float(np.mean(share == 1)),
                                       error_when_unanimous=float((~ok[share == 1]).mean()) if (share == 1).any() else 0.0,
                                       silent_share=float((share[~ok] == 1).mean()) if (~ok).any() else 0.0,
                                       auroc=float(auroc(share, ok))))
    (ROOT / "results/e1_expert_clean.json").write_text(json.dumps(report, indent=1))
    for name, r in report.items():
        print(f"\n{name} (n={r['n_items']})")
        print("  top-10:", {k: round(v, 3) for k, v in r["top10"].items()})
        for b in r["binned"]:
            print(f"   pair acc {b['mean_acc']:.2f}: rho {b['rho']:.3f} same-wrong {b['same_wrong']:.3f} (n={b['n']})")


if __name__ == "__main__":
    main()
