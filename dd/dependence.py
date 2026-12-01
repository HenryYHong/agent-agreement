"""Latent-factor model of agent errors, and what it predicts for agreement-based deferral.

Agent i on item q is correct iff U_iq > 0, where
    U_iq = mu_i + lam_i * Z_q + gam_i * F_{fam(i),q} + sqrt(1 - lam_i^2 - gam_i^2) * E_iq
Z_q is shared item difficulty, F is a per-family factor, E is noise, all standard normal.
A wrong agent picks the item's "attractor" wrong answer with prob pi, otherwise some other
wrong answer. Answer labels: 0 = gold, 1 = attractor, 2.. = other wrong answers.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.stats import norm

_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)


@dataclass
class PanelModel:
    mu: np.ndarray    # (k,) probit of each agent's accuracy
    lam: np.ndarray   # (k,) loading on shared item difficulty
    gam: np.ndarray   # (k,) loading on the agent's family factor
    fam: np.ndarray   # (k,) family id per agent
    pi: float         # P(wrong agent picks the attractor)
    m: int | None     # number of answer options, None for open-ended answers

    def subset(self, idx):
        idx = np.asarray(idx)
        return PanelModel(self.mu[idx], self.lam[idx], self.gam[idx], self.fam[idx], self.pi, self.m)


def _phi2_excess(h, k, rho):
    """Phi2(h, k; rho) - Phi(h) Phi(k), integrating the bivariate density over r in [0, rho]."""
    r = 0.5 * rho * (_GL_X + 1)
    s = 1 - r ** 2
    dens = np.exp(-(h * h - 2 * r * h * k + k * k) / (2 * s)) / (2 * np.pi * np.sqrt(s))
    return float((0.5 * rho * _GL_W * dens).sum())


def tetrachoric(ci, cj, eps=1e-4):
    """Latent correlation between two agents' correctness under the probit model."""
    pi_, pj = np.clip(ci.mean(), eps, 1 - eps), np.clip(cj.mean(), eps, 1 - eps)
    h, k = norm.ppf(pi_), norm.ppf(pj)
    target = (ci & cj).mean() - pi_ * pj
    f = lambda rho: _phi2_excess(h, k, rho) - target
    if f(-0.99) > 0:
        return -0.99
    if f(0.99) < 0:
        return 0.99
    return brentq(f, -0.99, 0.99)


def _solve_pi(same_wrong_rate, m):
    """Invert P(two wrong agents give the same answer) = pi^2 + (1 - pi)^2 / (m - 2)."""
    r = same_wrong_rate
    if m is None:
        return float(np.sqrt(np.clip(r, 0, 1)))
    if m <= 2:
        return 1.0
    a, b, c = 1 + 1 / (m - 2), -2 / (m - 2), 1 / (m - 2) - r
    disc = b * b - 4 * a * c
    return float(np.clip((-b + np.sqrt(max(disc, 0))) / (2 * a), 0, 1))


def fit(correct, answers, fam=None, m=None):
    """Fit the model from an (items x agents) correctness matrix and the matching answer labels."""
    correct, answers = np.asarray(correct, bool), np.asarray(answers)
    k = correct.shape[1]
    fam = np.zeros(k, int) if fam is None else np.asarray(fam)
    mu = norm.ppf(np.clip(correct.mean(0), 1e-4, 1 - 1e-4))

    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    rho = np.array([tetrachoric(correct[:, i], correct[:, j]) for i, j in pairs])
    ii, jj = np.array(pairs).T
    same_fam = fam[ii] == fam[jj]
    use_fam = len(np.unique(fam)) > 1 and same_fam.any()

    def resid(x):
        lam, gam = x[:k], x[k:] if use_fam else np.zeros(k)
        return lam[ii] * lam[jj] + same_fam * gam[ii] * gam[jj] - rho

    x0 = np.r_[np.full(k, 0.5), np.full(k, 0.3)] if use_fam else np.full(k, 0.5)
    x = least_squares(resid, x0, bounds=(0, 0.99)).x
    lam, gam = x[:k], (x[k:] if use_fam else np.zeros(k))
    norm2 = lam ** 2 + gam ** 2
    scale = np.where(norm2 > 0.98, np.sqrt(0.98 / np.maximum(norm2, 1e-12)), 1.0)
    lam, gam = lam * scale, gam * scale

    both_wrong = ~correct[:, ii] & ~correct[:, jj]
    same = (answers[:, ii] == answers[:, jj]) & both_wrong
    rate = same.sum() / max(both_wrong.sum(), 1)
    return PanelModel(mu, lam, gam, fam, _solve_pi(rate, m), m)


def simulate(model, n, rng):
    """Draw n items from the model. Returns (correct, answers) with gold label 0."""
    k = len(model.mu)
    z = rng.standard_normal((n, 1))
    f = rng.standard_normal((n, model.fam.max() + 1))[:, model.fam]
    noise = np.sqrt(np.clip(1 - model.lam ** 2 - model.gam ** 2, 0, 1))
    u = model.mu + model.lam * z + model.gam * f + noise * rng.standard_normal((n, k))
    correct = u > 0
    attract = rng.random((n, k)) < model.pi
    if model.m is None:
        other = np.broadcast_to(2 + np.arange(k), (n, k))  # open-ended: other wrong answers never match
    else:
        other = rng.integers(2, max(model.m, 3), size=(n, k))
    answers = np.where(correct, 0, np.where(attract, 1, other))
    return correct, answers


def panel_outcomes(answers, gold=0):
    """Plurality answer per item, its vote share, and whether it is right.

    Ties go to the tied answer given by the lowest-index agent, so the gold answer gets no help.
    """
    answers = np.asarray(answers)
    n, k = answers.shape
    counts = (answers[:, :, None] == answers[:, None, :]).sum(2)
    top = counts.max(1)
    pick = np.argmax(counts == top[:, None], axis=1)
    plurality = answers[np.arange(n), pick]
    return top / k, plurality == np.broadcast_to(gold, (n,))


def deferral_curve(share, maj_correct):
    """For each vote-share threshold t, coverage and error rate of 'act if share >= t'."""
    out = []
    for t in np.unique(share)[::-1]:
        acted = share >= t
        out.append((float(t), float(acted.mean()), float((~maj_correct[acted]).mean())))
    return out


def predict(model, n_sim=200_000, seed=0):
    """Deferral curve the model predicts for this panel, by simulation."""
    _, answers = simulate(model, n_sim, np.random.default_rng(seed))
    return deferral_curve(*panel_outcomes(answers))


def independent(model):
    """Same accuracies but independent errors and uniform wrong answers: the naive baseline."""
    k = len(model.mu)
    pi = 0.0 if model.m is None else 1 / (model.m - 1)
    return PanelModel(model.mu, np.zeros(k), np.zeros(k), model.fam, pi, model.m)
