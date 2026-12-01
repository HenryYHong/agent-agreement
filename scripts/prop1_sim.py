"""Proposition 1 checked by direct simulation, plus the formula at the strongest HELM bin.

Setting of Proposition 1 (m = 10 options): option 0 is the true answer, each model picks it with
probability p and otherwise one of the 9 wrong options uniformly, independently of the other model.
A fraction eps of items is mislabeled with key = option 1, else key = 0. The measured rate is the
share of items where both models are scored wrong (answer != key) on which they pick the same option.
400,000 items per (p, eps), one generator with seed 0, compared with measured_same_wrong in
fig_noise_mechanism.py. The Monte Carlo standard error is the binomial one, sqrt(S(1-S)/n_both).
Also the formula at p = 0.829 (the strongest HELM bin, results/e1_corrected_judges.json), also with
p set so the measured accuracy under eps is 0.829, and the eps at which it equals that bin's rate.
Writes results/prop1_sim.json.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

spec = importlib.util.spec_from_file_location("fnm", Path(__file__).with_name("fig_noise_mechanism.py"))
fnm = importlib.util.module_from_spec(spec); spec.loader.exec_module(fnm)
ROOT = Path(__file__).resolve().parent.parent
N, M = 400_000, 10


def simulate(p, eps, rng):
    key = np.where(rng.random(N) < eps, 1, 0)
    a, b = [np.where(rng.random(N) < p, 0, rng.integers(1, M, N)) for _ in range(2)]
    both = (a != key) & (b != key)
    return ((a == b) & both).sum() / both.sum(), int(both.sum())


def clean_p(measured, eps):
    return (measured - eps / (M - 1)) / (1 - eps - eps / (M - 1))


def main():
    rng = np.random.default_rng(0)
    rows = []
    for p in (0.5, 0.6, 0.7, 0.8, 0.9):
        for eps in (0.01, 0.03, 0.05):
            sim, n_both = simulate(p, eps, rng)
            f = fnm.measured_same_wrong(p, eps, M)
            rows.append(dict(p=p, eps=eps, formula=float(f), simulated=float(sim), abs_dev=float(abs(sim - f)), n_both_wrong=n_both,
                             mc_se=float(np.sqrt(f * (1 - f) / n_both))))
    worst = max(rows, key=lambda r: r["abs_dev"])
    bins = json.loads((ROOT / "results/e1_corrected_judges.json").read_text())["original"]["binned"]
    top = bins[-1]
    out = dict(n_items=N, m=M, seed=0, rows=rows, max_abs_dev=worst["abs_dev"], worst_setting=worst,
               max_abs_dev_in_se=max(r["abs_dev"] / r["mc_se"] for r in rows), max_mc_se=max(r["mc_se"] for r in rows),
               formula_at_p0829={str(e): float(fnm.measured_same_wrong(0.829, e, M)) for e in (0.03, 0.05)},
               # p in the proposition is accuracy on clean items; measured accuracy is (1-eps)p + eps(1-p)/(m-1)
               formula_at_measured_acc_0829={str(e): float(fnm.measured_same_wrong(clean_p(0.829, e), e, M)) for e in (0.03, 0.05)},
               eps_matching_0644_at_p0829=float(brentq(lambda e: fnm.measured_same_wrong(0.829, e, M) - 0.644, 1e-6, 0.5)),
               eps_matching_strongest_bin_exact=dict(p=top["mean_acc"], same_wrong=top["same_wrong"],
                                                     eps=float(brentq(lambda e: fnm.measured_same_wrong(top["mean_acc"], e, M) - top["same_wrong"], 1e-6, 0.5))))
    # The comparison the paper uses: curves evaluated at the accuracy a model measures against the noisy key.
    def at_measured(acc, e):
        return float(fnm.measured_same_wrong(clean_p(acc, e), e, M))
    out["at_measured_accuracy"] = dict(
        strongest_bin=dict(acc=top["mean_acc"], same_wrong=top["same_wrong"],
                           S={str(e): at_measured(top["mean_acc"], e) for e in (0.024, 0.03, 0.048, 0.05)},
                           eps_matching=float(brentq(lambda e: at_measured(top["mean_acc"], e) - top["same_wrong"], 1e-6, 0.3))),
        acc_050={str(e): at_measured(0.5, e) for e in (0.03, 0.05)}, acc_090={str(e): at_measured(0.9, e) for e in (0.03, 0.05)},
        second_bin=dict(acc=bins[1]["mean_acc"], same_wrong=bins[1]["same_wrong"],
                        S={str(e): at_measured(bins[1]["mean_acc"], e) for e in (0.03, 0.05)}))
    (ROOT / "results/prop1_sim.json").write_text(json.dumps(out, indent=1))
    print("at measured accuracy:", json.dumps(out["at_measured_accuracy"]))
    for r in rows:
        print(f"p {r['p']} eps {r['eps']}: formula {r['formula']:.4f} sim {r['simulated']:.4f} dev {r['abs_dev']:.4f} se {r['mc_se']:.4f} (n both wrong {r['n_both_wrong']})")
    print(f"max |dev| {out['max_abs_dev']:.4f} at p {worst['p']} eps {worst['eps']} (se there {worst['mc_se']:.4f}); "
          f"max |dev|/se {out['max_abs_dev_in_se']:.2f}")
    print("formula at p=0.829:", {k: round(v, 4) for k, v in out["formula_at_p0829"].items()},
          "at measured acc 0.829:", {k: round(v, 4) for k, v in out["formula_at_measured_acc_0829"].items()},
          f"| eps for 0.644: {out['eps_matching_0644_at_p0829']:.4f} | exact bin: {out['eps_matching_strongest_bin_exact']}")


if __name__ == "__main__":
    main()
