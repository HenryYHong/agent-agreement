"""Learn-then-test threshold for "act if score >= t, else escalate to a human".

Guarantee: with probability >= 1 - delta over the calibration draw, the error rate among
acted-on test items is <= alpha (Angelopoulos et al. 2021, fixed-sequence testing).
Given the acted set size n_t, the acted calibration items are i.i.d. from the conditional
distribution, so their error count is Binomial(n_t, R(t)) and the binomial tail is a valid p-value.
"""
import numpy as np
from scipy.stats import binom


def ltt_threshold(score, correct, alpha, delta=0.1, min_acted=1):
    """Lowest threshold that passes fixed-sequence testing from the strictest threshold down.

    Returns None if even the strictest threshold fails (escalate everything).
    """
    score, correct = np.asarray(score, float), np.asarray(correct, bool)
    chosen = None
    for t in np.unique(score)[::-1]:
        acted = score >= t
        n = int(acted.sum())
        if n < min_acted:
            continue
        errors = int((~correct[acted]).sum())
        p_value = binom.cdf(errors, n, alpha)  # H0: risk > alpha
        if p_value > delta:
            break
        chosen = t
    return chosen


def evaluate(score, correct, threshold):
    """Coverage and selective risk on held-out data for a chosen threshold."""
    score, correct = np.asarray(score, float), np.asarray(correct, bool)
    if threshold is None:
        return 0.0, 0.0
    acted = score >= threshold
    cov = float(acted.mean())
    risk = float((~correct[acted]).mean()) if acted.any() else 0.0
    return cov, risk
