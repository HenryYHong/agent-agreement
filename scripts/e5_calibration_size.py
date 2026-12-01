"""How much labeled data does it take to set an escalation threshold with a risk guarantee?

For a frontier panel, sweep calibration-set size n. For each n, draw a calibration sample, choose
the vote-share threshold with learn-then-test at risk alpha and delta=0.1, and evaluate coverage
and realized risk on held-out items. Reports the automation a practitioner actually gets for n
labels, and how often the guarantee holds.
"""
import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from dd import dependence as dep
from dd.data import load
from dd.risk_control import evaluate, ltt_threshold

spec = importlib.util.spec_from_file_location("e1c", Path(__file__).with_name("e1_corrected.py"))
e1c = importlib.util.module_from_spec(spec); spec.loader.exec_module(e1c)

ROOT = Path(__file__).resolve().parent.parent
SIZES = [25, 50, 100, 200, 300, 500]
BLUE, ORANGE, MUTED, GRID, INK = "#2a78d6", "#eb6834", "#52514e", "#e4e3df", "#0b0b0b"


def main(alpha=0.05, delta=0.1, reps=400):
    d = load("mmlu_pro")
    C, A = d["correct"], d["answers"]
    gold_c, keep, _ = e1c.corrected_labels(d, "judges")
    top = np.argsort(-C.mean(0))[:10]
    share, ok = dep.panel_outcomes(A[keep][:, top], gold_c[keep])
    n_items = len(share)
    rng = np.random.default_rng(0)
    out = {}
    for n in SIZES:
        cov, risk, none = [], [], 0
        for _ in range(reps):
            perm = rng.permutation(n_items)
            cal, test = perm[:n], perm[n:]
            t = ltt_threshold(share[cal], ok[cal], alpha, delta)
            c, r = evaluate(share[test], ok[test], t)
            cov.append(c); risk.append(r); none += t is None
        out[n] = dict(coverage=float(np.mean(cov)), coverage_p10=float(np.percentile(cov, 10)),
                      risk=float(np.mean(risk)), violations=float(np.mean(np.array(risk) > alpha)),
                      no_threshold=none / reps)
        print(f"n={n:4d}: automation {out[n]['coverage']:.2f} (10th pct {out[n]['coverage_p10']:.2f}), "
              f"realized risk {out[n]['risk']:.3f}, target missed in {out[n]['violations']:.2f} of runs, "
              f"no usable threshold in {out[n]['no_threshold']:.2f}")
    (ROOT / "results/e5_calibration_size.json").write_text(json.dumps(out, indent=1))

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, ax = plt.subplots(figsize=(5, 3.2))
    xs = list(out)
    ax.plot(xs, [out[n]["coverage"] for n in xs], "-o", color=BLUE, lw=2, label="mean automation")
    ax.fill_between(xs, [out[n]["coverage_p10"] for n in xs], [out[n]["coverage"] for n in xs],
                    color=BLUE, alpha=.15, label="10th percentile to mean")
    ax.set_xlabel("labeled calibration items")
    ax.set_ylabel(f"share of items automated at {int(alpha*100)}% risk")
    ax.set_ylim(0, 1); ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(ROOT / "results/fig_calibration_size.png", dpi=200)
    print("saved results/fig_calibration_size.png")


if __name__ == "__main__":
    main()
