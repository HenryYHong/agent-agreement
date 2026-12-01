"""Figure: risk-coverage of vote share for frontier panels with original vs corrected MMLU-Pro keys."""
import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from dd import dependence as dep
from dd.data import load

spec = importlib.util.spec_from_file_location("e1c", Path(__file__).with_name("e1_corrected.py"))
e1c = importlib.util.module_from_spec(spec); spec.loader.exec_module(e1c)

ROOT = Path(__file__).resolve().parent.parent
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def curve(A, g, idx):
    """Coverage and selective risk at every vote-share threshold (ties kept together)."""
    share, ok = dep.panel_outcomes(A[:, idx], g)
    pts = []
    for t in np.unique(share)[::-1]:
        acted = share >= t
        pts.append((acted.mean(), (~ok[acted]).mean()))
    return np.array(pts)


def main():
    d = load("mmlu_pro")
    C, A, g = d["correct"], d["answers"], d["gold"]
    gold_c, keep, _ = e1c.corrected_labels(d, "judges")
    order = np.argsort(-C.mean(0))
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.3), sharey=True)
    for ax, (k, title) in zip(axes, ((10, "Top-10 panel"), (5, "Top-5 panel"))):
        idx = order[:k]
        for (gg, kk), color, lab in (((g, np.ones(len(g), bool)), BLUE, "original keys"),
                                     ((gold_c, keep), ORANGE, "corrected keys")):
            pts = curve(A[kk], gg[kk], idx)
            ax.plot(pts[:, 0], pts[:, 1], "-o", color=color, lw=2, ms=5, label=lab)
        for a in (0.02, 0.05):
            ax.axhline(a, color=MUTED, lw=.8, ls="--")
            ax.text(0.02, a + .002, f"{int(a * 100)}% risk", color=MUTED, fontsize=8)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("coverage (share of items acted on)")
        ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
        ax.set_xlim(0, 1.02)
    axes[0].set_ylabel("error rate among acted items")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, .9))
    fig.tight_layout()
    fig.savefig(ROOT / "results/fig_labels.png", dpi=200)
    print("saved results/fig_labels.png")


if __name__ == "__main__":
    main()
