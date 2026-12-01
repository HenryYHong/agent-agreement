"""Label noise alone makes strong models look like they share mistakes.

Two models with accuracy p on correctly keyed items make independent errors spread uniformly over
the m-1 wrong options. A fraction eps of items has a wrong key; on those items each model gives
the true answer with probability p (scored wrong) and the keyed option with probability
(1-p)/(m-1) (scored right). The measured rate of choosing the same wrong option given both are
scored wrong is then

  [(1-eps)(1-p)^2/(m-1) + eps*(p^2 + (1-p)^2 (m-2)/(m-1)^2)] / [(1-eps)(1-p)^2 + eps*(1-(1-p)/(m-1))^2]

which tends to 1 as p -> 1 for any eps > 0. We plot it for a few eps against the accuracy a model measures under that noise,
(1-eps)p + eps(1-p)/(m-1), next to the binned HELM pairs with original and corrected keys.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def measured_same_wrong(p, eps, m=10):
    q = (1 - p) / (m - 1)  # chance of each specific wrong option on clean items
    clean_both = (1 - p) ** 2
    clean_same = (1 - p) ** 2 / (m - 1)
    # mislabeled item: options are the true answer T (prob p), the keyed option K (prob q), and m-2 others (prob q each)
    noisy_both = (1 - q) ** 2
    noisy_same = p ** 2 + (m - 2) * q ** 2
    return ((1 - eps) * clean_same + eps * noisy_same) / ((1 - eps) * clean_both + eps * noisy_both)


def measured_acc(p, eps, m=10):
    """Accuracy scored against the key when a fraction eps of keys is wrong."""
    return (1 - eps) * p + eps * (1 - p) / (m - 1)


def main():
    rep = json.loads((ROOT / "results/e1_corrected_judges.json").read_text())
    p = np.linspace(0.2, 0.97, 200)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    for eps, ls in ((0.01, ":"), (0.03, "--"), (0.05, "-.")):
        # x is the accuracy a model measures against the noisy key, (1-eps)p + eps(1-p)/(m-1),
        # so the curves sit on the same axis as the HELM pairs
        ax.plot(measured_acc(p, eps), measured_same_wrong(p, eps), color=MUTED, lw=1.4, ls=ls,
                label=f"independent errors, {int(eps * 100)}% wrong keys")
    for name, color, lab in (("original", BLUE, "HELM pairs, original keys"), ("corrected", ORANGE, "HELM pairs, relabel-and-drop keys")):
        b = rep[name]["binned"]
        x = [bb["mean_acc"] for bb in b]
        ax.plot(x, [bb["same_wrong"] for bb in b], "-o", color=color, lw=2, ms=5, label=lab)
    ax.axhline(1 / 9, color=GRID, lw=1)
    ax.set_xlabel("accuracy scored against the key (pairs: mean)")
    ax.set_ylabel("P(same wrong option | both scored wrong)")
    ax.set_ylim(0, 1); ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(ROOT / "results/fig_noise_mechanism.png", dpi=200)
    for acc in (0.5, 0.7, 0.85, 0.9):
        print(f"p={acc}: " + ", ".join(f"eps={e}: {measured_same_wrong(acc, e):.3f}" for e in (0.0, 0.01, 0.03, 0.05)))


if __name__ == "__main__":
    main()
