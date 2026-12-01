"""E0: on synthetic agents with known error dependence, can the fitted model predict how
held-out panels defer, and how much better is it than assuming independent errors?

Setup mirrors a real benchmark: 2,000 items, fit on half, evaluate panels on the other half.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from dd import dependence as dep
from dd.sim import random_population

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(0)

pop = random_population(n_agents=12, n_fam=3, seed=7)
correct, answers = dep.simulate(pop, 2000, rng)
cal, test = slice(0, 1000), slice(1000, 2000)
fitted = dep.fit(correct[cal], answers[cal], fam=pop.fam, m=pop.m)


def unanimous_and_majority(curve, k):
    """Pull (coverage, risk) at share == 1 and at share > 1/2 out of a deferral curve."""
    by_t = {round(t, 6): (c, r) for t, c, r in curve}
    maj_t = min(t for t in by_t if t > 0.5)
    return by_t[1.0], by_t[maj_t]


rows = []
for trial in range(300):
    k = rng.choice([3, 5])
    if trial % 3 == 0:  # one family only
        f = rng.integers(3)
        pool = np.flatnonzero(pop.fam == f)
        idx = rng.choice(pool, size=min(k, len(pool)), replace=False)
    else:
        idx = rng.choice(12, size=k, replace=False)
    emp = dep.deferral_curve(*dep.panel_outcomes(answers[test][:, idx]))
    pred = dep.predict(fitted.subset(idx), n_sim=50_000, seed=trial)
    naive = dep.predict(dep.independent(fitted.subset(idx)), n_sim=50_000, seed=trial)
    (eu, em), (pu, pm), (nu, nm) = (unanimous_and_majority(c, len(idx)) for c in (emp, pred, naive))
    rows.append(dict(k=int(len(idx)), same_family=bool(len(set(pop.fam[idx])) == 1),
                     emp_unan=eu, pred_unan=pu, naive_unan=nu, emp_maj=em, pred_maj=pm, naive_maj=nm))


def mae(key_pred, key_emp, part):
    return float(np.mean([abs(r[key_pred][part] - r[key_emp][part]) for r in rows]))


summary = {
    "unanimous_coverage_mae": {"model": mae("pred_unan", "emp_unan", 0), "independent": mae("naive_unan", "emp_unan", 0)},
    "unanimous_risk_mae": {"model": mae("pred_unan", "emp_unan", 1), "independent": mae("naive_unan", "emp_unan", 1)},
    "majority_risk_mae": {"model": mae("pred_maj", "emp_maj", 1), "independent": mae("naive_maj", "emp_maj", 1)},
    "mean_empirical_unanimous_risk": float(np.mean([r["emp_unan"][1] for r in rows])),
    "mean_independent_unanimous_risk": float(np.mean([r["naive_unan"][1] for r in rows])),
}

# How error dependence hides errors from disagreement (the "debate adds dependence" story).
# Same 5 agents, same accuracies. Sweep the shared-difficulty loading and the misconception rate,
# and measure the share of the panel's wrong answers that come with a unanimous vote.
from dd.metrics import auroc

base = pop.subset([0, 1, 2, 3, 4])
sweep = []
for pi in (0.3, 0.6, 0.9):
    for lam in np.linspace(0, 0.9, 10):
        model = dep.PanelModel(base.mu, np.full(5, lam), np.zeros(5), np.zeros(5, int), pi, base.m)
        _, ans = dep.simulate(model, 100_000, np.random.default_rng(1))
        share, ok = dep.panel_outcomes(ans)
        sweep.append(dict(pi=pi, lam=float(lam), latent_corr=float(lam ** 2),
                          panel_accuracy=float(ok.mean()),
                          silent_error_share=float((share[~ok] == 1).mean()),
                          auroc_vote_share=auroc(share, ok)))
summary["dependence_sweep"] = sweep

(OUT / "e0_synthetic.json").write_text(json.dumps(summary, indent=1))
print(json.dumps({k: v for k, v in summary.items() if k != "dependence_sweep"}, indent=1))
for s in sweep:
    print(f"pi {s['pi']:.1f}, latent corr {s['latent_corr']:.2f}: panel acc {s['panel_accuracy']:.3f}, "
          f"silent errors {s['silent_error_share']:.3f}, AUROC {s['auroc_vote_share']:.3f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
emp = [r["emp_unan"][1] for r in rows]
ax[0].scatter(emp, [r["pred_unan"][1] for r in rows], s=10, label="dependence model")
ax[0].scatter(emp, [r["naive_unan"][1] for r in rows], s=10, label="independent errors", alpha=0.6)
lim = max(emp) * 1.1
ax[0].plot([0, lim], [0, lim], "k--", lw=1)
ax[0].set(xlabel="observed error when unanimous (held-out items)", ylabel="predicted",
          title="False-consensus risk, 300 held-out panels")
ax[0].legend()
for pi in (0.3, 0.6, 0.9):
    pts = [s for s in sweep if s["pi"] == pi]
    ax[1].plot([s["latent_corr"] for s in pts], [s["silent_error_share"] for s in pts], "o-",
               label=f"wrong agents share a misconception, pi = {pi}")
ax[1].set(xlabel="latent error correlation between agents", ylabel="share of panel errors that are unanimous",
          title="Errors disagreement can never catch")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "e0_synthetic.png", dpi=150)
