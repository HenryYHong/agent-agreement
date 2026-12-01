"""Does provider diversity improve agreement as a deferral signal, once capability is controlled?

We build 5-model panels from HELM MMLU-Pro that are either all from one provider or all from
different providers, and match the two groups on mean panel accuracy by binning. Reported per bin:
silent error share (errors the panel made unanimously), AUROC of vote share, and coverage at 5% risk.
Run with --labels expert_ok to repeat on the expert-verified subset (no LLM judges in the loop).
"""
import argparse
import json
import re
import glob
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from dd import dependence as dep
from dd.data import load
from dd.metrics import auroc

ROOT = Path(__file__).resolve().parent.parent
norm = lambda s: re.sub(r"\W+", " ", str(s).lower()).strip()


def expert_ok_mask(d):
    red = pd.concat([pd.read_parquet(f) for f in glob.glob(str(ROOT / "data/external/redux/*.parquet"))])
    red["k"] = red["question"].map(lambda s: norm(s)[:150])
    lab = red.drop_duplicates("k").set_index("k")["error_type"].to_dict()
    insts = {i["id"]: i for i in json.loads((ROOT / "data/helm/mmlu_pro_instances.json").read_text())}
    return np.array([lab.get(norm(insts[str(i)]["input"]["text"])[:150]) == "ok" for i in d["ids"]])


def panel_stats(A, g, idx):
    share, ok = dep.panel_outcomes(A[:, idx], g)
    err = ~ok
    best_cov = 0.0
    for t in np.unique(share):
        acted = share >= t
        if (~ok[acted]).mean() <= 0.05:
            best_cov = max(best_cov, acted.mean())
    return dict(acc=ok.mean(), silent=(share[err] == 1).mean() if err.any() else 0.0,
                auroc=auroc(share, ok), unanimous=np.mean(share == 1), cov5=best_cov)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="all", choices=["all", "expert_ok"])
    ap.add_argument("--panels", type=int, default=4000)
    args = ap.parse_args()
    d = load("mmlu_pro")
    m = expert_ok_mask(d) if args.labels == "expert_ok" else np.ones(len(d["ids"]), bool)
    C, A, g, prov = d["correct"][m], d["answers"][m], d["gold"][m], d["provider"]
    acc = C.mean(0)
    by_prov = defaultdict(list)
    for k, p in enumerate(prov):
        by_prov[p].append(k)
    big = [p for p, v in by_prov.items() if len(v) >= 5]
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(args.panels):
        p = big[rng.integers(len(big))]
        same = rng.choice(by_prov[p], 5, replace=False)
        rows.append(("same provider", same))
    provs = list(by_prov)
    for _ in range(args.panels):
        ps = rng.choice(len(provs), 5, replace=False)
        diff = np.array([by_prov[provs[i]][rng.integers(len(by_prov[provs[i]]))] for i in ps])
        rows.append(("different providers", diff))
    recs = []
    for kind, idx in rows:
        st = panel_stats(A, g, idx)
        st.update(kind=kind, mean_acc=float(acc[idx].mean()))
        recs.append(st)
    df = pd.DataFrame(recs)
    df["bin"] = pd.cut(df.mean_acc, [0, .5, .6, .7, .8, 1])
    out = {}
    print(f"labels={args.labels}, items={m.sum()}, panels={len(df)}")
    print(f"{'accuracy bin':>14} {'n same/diff':>12}  silent share      AUROC         coverage@5% risk")
    for b, grp in df.groupby("bin", observed=True):
        a = grp[grp.kind == "same provider"]; c = grp[grp.kind == "different providers"]
        if len(a) < 30 or len(c) < 30:
            continue
        out[str(b)] = {k: dict(same=float(a[k].mean()), diff=float(c[k].mean()), n_same=len(a), n_diff=len(c))
                       for k in ("silent", "auroc", "cov5", "acc")}
        print(f"{str(b):>14} {len(a):5d}/{len(c):<6d}  {a.silent.mean():.3f} -> {c.silent.mean():.3f}   "
              f"{a.auroc.mean():.3f} -> {c.auroc.mean():.3f}   {a.cov5.mean():.3f} -> {c.cov5.mean():.3f}")
    (ROOT / f"results/e4_heterogeneity_{args.labels}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
