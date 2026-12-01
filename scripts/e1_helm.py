"""E1: does the error-dependence model predict how real panels defer?

Data: HELM MMLU-Pro, 69 models x 1000 items. For each split, fit on n_cal items, then for random
panels compare predicted vs observed (on 500 held-out items) deferral quantities:
  unan_cov     share of items where the panel is unanimous
  unan_risk    error rate when unanimous (false-consensus risk)
  maj_risk     error rate when a strict majority agrees
  silent       share of the panel's errors that are unanimous (invisible to disagreement)
  auroc        AUROC of vote share for plurality correctness
Predictors: the fitted dependence model, the same accuracies with independent errors, and the
direct estimate (measure the panel on the n_cal calibration items).
"""
import json
from pathlib import Path

import numpy as np

from dd import dependence as dep
from dd.data import load
from dd.metrics import auroc

OUT = Path(__file__).resolve().parent.parent / "results"
QUANTS = ["unan_cov", "unan_risk", "maj_risk", "silent", "auroc"]


def quantities(answers, gold=0):
    share, ok = dep.panel_outcomes(answers, gold)
    unan, maj = share == 1, share > 0.5
    return dict(unan_cov=unan.mean(),
                unan_risk=(~ok[unan]).mean() if unan.any() else 0.0,
                maj_risk=(~ok[maj]).mean() if maj.any() else 0.0,
                silent=(share[~ok] == 1).mean() if (~ok).any() else 0.0,
                auroc=auroc(share, ok))


def predicted(model, n_sim, seed):
    _, ans = dep.simulate(model, n_sim, np.random.default_rng(seed))
    return quantities(ans)


def main(splits=10, panels_per_split=150, n_cals=(100, 250, 500), n_sim=40_000):
    d = load("mmlu_pro")
    C, A, g, prov = d["correct"], d["answers"], d["gold"], d["provider"]
    n, k = C.shape
    fam = np.unique(prov, return_inverse=True)[1]
    top20 = np.argsort(-C.mean(0))[:20]
    rng = np.random.default_rng(0)
    records = []
    for s in range(splits):
        perm = rng.permutation(n)
        test, pool = perm[:500], perm[500:]
        panels = []
        for p in range(panels_per_split):
            size = rng.choice([3, 5, 7])
            src = top20 if p % 2 else np.arange(k)
            panels.append((size, "top20" if p % 2 else "all", rng.choice(src, size, replace=False)))
        truth = [quantities(A[test][:, idx], g[test]) for _, _, idx in panels]
        for n_cal in n_cals:
            cal = pool[:n_cal]
            fitted = dep.fit(C[cal], A[cal], fam=fam, m=10)
            for (size, src, idx), tr in zip(panels, truth):
                sub = fitted.subset(idx)
                rec = dict(split=s, n_cal=n_cal, size=int(size), pool=src, truth=tr,
                           model=predicted(sub, n_sim, s),
                           independent=predicted(dep.independent(sub), n_sim, s),
                           direct=quantities(A[cal][:, idx], g[cal]))
                records.append(rec)
        print(f"split {s + 1}/{splits} done", flush=True)

    summary = {}
    for n_cal in n_cals:
        for pool_name in ("all", "top20"):
            rs = [r for r in records if r["n_cal"] == n_cal and r["pool"] == pool_name]
            row = {}
            for q in QUANTS:
                t = np.array([r["truth"][q] for r in rs])
                ok = ~np.isnan(t)
                row[q] = {p: float(np.nanmean(np.abs(np.array([r[p][q] for r in rs])[ok] - t[ok])))
                          for p in ("model", "independent", "direct")}
                row[q]["truth_mean"] = float(np.nanmean(t))
            summary[f"n_cal={n_cal},pool={pool_name}"] = row
    (OUT / "e1_helm_prediction.json").write_text(json.dumps(summary, indent=1))
    (OUT / "e1_helm_records.json").write_text(json.dumps(records, default=float))
    for key, row in summary.items():
        print(key)
        for q, v in row.items():
            print(f"  {q:10s} truth {v['truth_mean']:.3f} | MAE model {v['model']:.4f}  "
                  f"independent {v['independent']:.4f}  direct {v['direct']:.4f}")


if __name__ == "__main__":
    main()
