"""Selective prediction metrics. Higher score = more confident the answer is right."""
import numpy as np
from scipy.stats import rankdata


def auroc(score, correct):
    """P(score of a random correct item > score of a random wrong item), ties count half."""
    score, correct = np.asarray(score, float), np.asarray(correct, bool)
    n_pos, n_neg = correct.sum(), (~correct).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[correct].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def risk_coverage(score, correct):
    """Error rate among the top-k most confident items, for every k. Ties are broken by input order."""
    order = np.argsort(-np.asarray(score, float), kind="stable")
    wrong = ~np.asarray(correct, bool)[order]
    k = np.arange(1, len(order) + 1)
    return k / len(order), np.cumsum(wrong) / k


def aurc(score, correct):
    """Area under the risk-coverage curve (lower is better)."""
    return float(risk_coverage(score, correct)[1].mean())


def automation_at_risk(score, correct, alpha):
    """Largest coverage whose selective risk is <= alpha, picking thresholds on the same data (oracle, no guarantee).

    Only thresholds between distinct score values are allowed, so tied items are kept or dropped together.
    """
    score, correct = np.asarray(score, float), np.asarray(correct, bool)
    best = 0.0
    for t in np.unique(score):
        acted = score >= t
        if (~correct[acted]).mean() <= alpha:
            best = max(best, acted.mean())
    return best
