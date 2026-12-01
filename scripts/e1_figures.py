"""E1 descriptive results: how error dependence between HELM models changes with capability and provider.

Outputs:
  results/e1_pairs.npz           pairwise stats per task
  results/e1_dependence.json     binned means and model-bootstrap regression coefficients
  results/fig_dependence.png     correlated failure and shared misconception vs pair accuracy
  results/e1_prediction_table.md prediction MAE table from e1_helm.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from dd import dependence as dep
from dd.data import load

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BINS = [(0, .4), (.4, .55), (.55, .7), (.7, .8), (.8, 1.01)]


def pairs(task):
    d = load(task)
    C, A, P = d["correct"], d["answers"], d["provider"]
    acc = C.mean(0)
    rows = []
    for i in range(C.shape[1]):
        for j in range(i + 1, C.shape[1]):
            bw = ~C[:, i] & ~C[:, j]
            sw = ((A[:, i] == A[:, j]) & bw).sum() / bw.sum() if d["has_labels"] and bw.sum() else np.nan
            rows.append((i, j, (acc[i] + acc[j]) / 2, abs(acc[i] - acc[j]), float(P[i] == P[j]),
                         dep.tetrachoric(C[:, i], C[:, j]), sw))
    return np.array(rows), d


def regress(R, col, n_models, reps=300, seed=0):
    """OLS of a pair statistic on mean accuracy, accuracy gap and same provider, with model-level bootstrap."""
    def fit(rows):
        X = np.c_[np.ones(len(rows)), rows[:, 2], rows[:, 3], rows[:, 4]]
        y = rows[:, col]
        ok = ~np.isnan(y)
        return np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
    coef = fit(R)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(reps):
        keep = set(rng.choice(n_models, n_models, replace=True))
        sub = R[[int(a) in keep and int(b) in keep for a, b in R[:, :2]]]
        if len(sub) > 20:
            boots.append(fit(sub))
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    names = ["intercept", "mean_accuracy", "accuracy_gap", "same_provider"]
    return {n: dict(coef=float(c), ci=[float(a), float(b)]) for n, c, a, b in zip(names, coef, lo, hi)}


def binned(R, col):
    out = []
    for lo, hi in BINS:
        s = (R[:, 2] >= lo) & (R[:, 2] < hi)
        for same in (0.0, 1.0):
            t = s & (R[:, 4] == same) & ~np.isnan(R[:, col])
            if t.sum() >= 5:
                out.append(dict(bin=[lo, min(hi, 1.0)], same_provider=bool(same), n=int(t.sum()),
                                mean=float(R[t, col].mean()), sd=float(R[t, col].std())))
    return out


def main():
    results, data = {}, {}
    for task in ("mmlu_pro", "gpqa", "omni_math"):
        R, d = pairs(task)
        data[task] = R
        k = len(d["models"])
        results[task] = dict(n_models=k, n_items=int(d["correct"].shape[0]),
                             rho_binned=binned(R, 5), rho_regression=regress(R, 5, k))
        if d["has_labels"]:
            results[task].update(samewrong_binned=binned(R, 6), samewrong_regression=regress(R, 6, k))
    np.savez(OUT / "e1_pairs.npz", **data)
    (OUT / "e1_dependence.json").write_text(json.dumps(results, indent=1))

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharex=True)
    panels = [("mmlu_pro", 5, "Correlated failure, MMLU-Pro", "latent error correlation"),
              ("mmlu_pro", 6, "Shared wrong answer, MMLU-Pro", "P(same wrong option | both wrong)"),
              ("gpqa", 5, "Correlated failure, GPQA", "latent error correlation")]
    for ax, (task, col, title, ylab) in zip(axes, panels):
        R = data[task]
        for same, color, lab in ((0.0, BLUE, "different provider"), (1.0, ORANGE, "same provider")):
            s = R[:, 4] == same
            ax.scatter(R[s, 2], R[s, col], s=4, color=color, alpha=.18, linewidths=0)
            mids, means = [], []
            for lo, hi in BINS:
                t = s & (R[:, 2] >= lo) & (R[:, 2] < hi) & ~np.isnan(R[:, col])
                if t.sum() >= 5:
                    mids.append(R[t, 2].mean()); means.append(R[t, col].mean())
            ax.plot(mids, means, "-o", color=color, lw=2, ms=5, label=lab)
        if col == 6:
            ax.axhline(1 / 9, color=MUTED, lw=1, ls="--")
            ax.text(0.2, 1 / 9 + .015, "chance (1 of 9 wrong options)", color=MUTED, fontsize=8)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("mean accuracy of the pair")
        ax.set_ylabel(ylab)
        ax.grid(color=GRID, lw=.6)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_dependence.png", dpi=200)

    pred = json.loads((OUT / "e1_helm_prediction.json").read_text())
    lines = ["| calibration items | panels | quantity | observed mean | dependence model | independent errors | direct estimate |",
             "|---|---|---|---|---|---|---|"]
    names = dict(unan_cov="coverage when unanimous", unan_risk="error when unanimous", maj_risk="error when majority",
                 silent="share of errors that are unanimous", auroc="AUROC of vote share")
    for key, row in pred.items():
        n_cal, pool = key.replace("n_cal=", "").split(",pool=")
        for q, v in row.items():
            lines.append(f"| {n_cal} | {'top 20 models' if pool == 'top20' else 'all models'} | {names[q]} | "
                         f"{v['truth_mean']:.3f} | {v['model']:.3f} | {v['independent']:.3f} | {v['direct']:.3f} |")
    (OUT / "e1_prediction_table.md").write_text("Mean absolute error over 10 splits x 150 panels.\n\n" + "\n".join(lines) + "\n")
    for task, r in results.items():
        print(task, {k: (round(v["coef"], 3), [round(x, 3) for x in v["ci"]]) for k, v in r["rho_regression"].items()})
        if "samewrong_regression" in r:
            print("  same-wrong", {k: (round(v["coef"], 3), [round(x, 3) for x in v["ci"]]) for k, v in r["samewrong_regression"].items()})


if __name__ == "__main__":
    main()
