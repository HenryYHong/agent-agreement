import numpy as np
from scipy.stats import norm

from dd import dependence as dep
from dd.metrics import auroc, aurc, risk_coverage
from dd.risk_control import evaluate, ltt_threshold
from dd.sim import random_population


def test_auroc_extremes():
    y = np.array([1, 1, 0, 0], bool)
    assert auroc([0.9, 0.8, 0.2, 0.1], y) == 1.0
    assert auroc([0.1, 0.2, 0.8, 0.9], y) == 0.0
    assert auroc([0.5, 0.5, 0.5, 0.5], y) == 0.5


def test_risk_coverage_end_is_overall_error():
    rng = np.random.default_rng(0)
    y = rng.random(1000) < 0.7
    cov, risk = risk_coverage(rng.random(1000), y)
    assert cov[-1] == 1.0 and np.isclose(risk[-1], 1 - y.mean())
    assert aurc(y.astype(float), y) < aurc(rng.random(1000), y)


def test_tetrachoric_recovers_latent_correlation():
    rng = np.random.default_rng(1)
    rho = 0.6
    x = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=200_000)
    ci, cj = x[:, 0] < norm.ppf(0.7), x[:, 1] < norm.ppf(0.55)
    assert abs(dep.tetrachoric(ci, cj) - rho) < 0.02


def test_fit_recovers_population():
    pop = random_population(seed=3)
    correct, answers = dep.simulate(pop, 40_000, np.random.default_rng(4))
    fitted = dep.fit(correct, answers, fam=pop.fam, m=pop.m)
    assert np.abs(fitted.mu - pop.mu).max() < 0.05
    assert np.abs(fitted.lam - pop.lam).max() < 0.08
    assert np.abs(fitted.gam - pop.gam).max() < 0.12
    assert abs(fitted.pi - pop.pi) < 0.03


def test_panel_outcomes_ties_do_not_favor_gold():
    share, ok = dep.panel_outcomes(np.array([[1, 0], [0, 1], [0, 0], [2, 2]]))
    assert list(share) == [0.5, 0.5, 1.0, 1.0]
    assert list(ok) == [False, True, True, False]


def test_ltt_keeps_its_guarantee():
    rng = np.random.default_rng(5)
    alpha, delta, violations, trials = 0.1, 0.1, 0, 300
    for _ in range(trials):
        s_cal, s_test = rng.random(500), rng.random(20_000)
        y_cal = rng.random(500) < 0.4 + 0.55 * s_cal
        y_test = rng.random(20_000) < 0.4 + 0.55 * s_test
        _, risk = evaluate(s_test, y_test, ltt_threshold(s_cal, y_cal, alpha, delta))
        violations += risk > alpha
    assert violations / trials <= delta + 0.03


def test_panel_runs_with_fake_agents(tmp_path, monkeypatch):
    from dd import llm, panel
    monkeypatch.setattr(llm, "CACHE", tmp_path)
    rounds = panel.run("2 + 2 = ?", ["3", "4", "5", "22"], ["fake:a", "fake:a", "fake:b"], rounds=2)
    assert len(rounds) == 3 and all(len(r) == 3 for r in rounds)
    assert all(t["answer"] in "ABCD" and 0.5 <= t["confidence"] <= 1 for r in rounds for t in r)
    again = panel.run("2 + 2 = ?", ["3", "4", "5", "22"], ["fake:a", "fake:a", "fake:b"], rounds=2)
    assert again == rounds  # second run is served from the cache


def test_parse_handles_markdown():
    from dd.panel import parse
    assert parse("blah\n**Answer:** (C)\n**Confidence:** 85", 4) == ("C", 0.85)
    assert parse("no answer here", 4) == (None, None)


def test_noise_proposition_matches_simulation():
    """Proposition 1's closed form matches a direct simulation of independent errors + bad keys."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("fnm", "scripts/fig_noise_mechanism.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    rng = np.random.default_rng(0)
    n, M = 300_000, 10
    for p, eps in ((0.9, 0.03), (0.6, 0.05), (0.75, 0.01)):
        noisy = rng.random(n) < eps
        def answer():
            right = rng.random(n) < p
            return np.where(right, 0, rng.integers(1, M, n))
        a, b = answer(), answer()
        key = np.where(noisy, 1, 0)
        both = (a != key) & (b != key)
        sim = ((a == b) & both).sum() / both.sum()
        assert abs(sim - m.measured_same_wrong(p, eps)) < 0.01, (p, eps, sim)


def test_expert_clean_filter_keeps_capability_trend():
    """The dependence trend must survive the expert-verified filter (paper's headline robustness)."""
    import json
    rep = json.load(open("results/e1_expert_clean.json"))
    b = rep["Redux expert-verified ok"]["binned"]
    assert b[-1]["same_wrong"] > b[0]["same_wrong"] + 0.25
    assert b[-1]["rho"] > b[0]["rho"] + 0.25
