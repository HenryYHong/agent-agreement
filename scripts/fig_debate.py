"""Figure: debate raises agreement and error dependence without a matching gain in correctness."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BLUE, ORANGE, MUTED, GRID, INK = "#2a78d6", "#eb6834", "#52514e", "#e4e3df", "#0b0b0b"
LABELS = {"mixed": "Mixed\n(3 models)", "same-opus": "Opus\n$\\times$3", "same-sonnet": "Sonnet\n$\\times$3", "same-fable": "Fable\n$\\times$3"}


def main(which="all"):
    rep = json.loads((ROOT / "results/e2_report_judges.json").read_text())[which]
    cfgs = [c for c in LABELS if c in rep]
    x = np.arange(len(cfgs))
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    panels = [("unanimous", lambda v, p: v[p]["unanimous"], "share of items with a unanimous vote"),
              (None, lambda v, p: v["dependence_pre" if p == "pre" else "dependence_post"]["latent_corr"],
               "latent error correlation between agents"),
              ("auroc_vote", lambda v, p: v[p]["auroc_vote"], "AUROC of vote share")]
    for ax, (_, get, ylab) in zip(axes, panels):
        for ph, color, lab in (("pre", BLUE, "blind round"), ("post", ORANGE, "after 2 debate rounds")):
            vals = [get(rep[c], ph) for c in cfgs]
            ax.bar(x + (0.2 if ph == "post" else -0.2), vals, 0.38, color=color, label=lab)
        ax.set_xticks(x); ax.set_xticklabels([LABELS[c] for c in cfgs], fontsize=8)
        ax.set_ylabel(ylab, fontsize=8.5)
        ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True)
    axes[2].axhline(0.5, color=MUTED, lw=1, ls="--")
    axes[2].text(-0.45, 0.52, "chance", color=MUTED, fontsize=7.5)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Debate raises agreement and error dependence (271 items)", fontsize=10.5, color=INK, x=.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(ROOT / "results/fig_debate.png", dpi=200)
    print("saved results/fig_debate.png")


if __name__ == "__main__":
    main()
