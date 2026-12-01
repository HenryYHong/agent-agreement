"""Synthetic agent populations with known error dependence, for checking the fitting code."""
import numpy as np
from scipy.stats import norm

from .dependence import PanelModel


def random_population(n_agents=12, n_fam=3, acc=(0.5, 0.85), lam=(0.5, 0.7), gam=(0.2, 0.4),
                      pi=0.5, m=10, seed=0):
    rng = np.random.default_rng(seed)
    return PanelModel(
        mu=norm.ppf(rng.uniform(*acc, n_agents)),
        lam=rng.uniform(*lam, n_agents),
        gam=rng.uniform(*gam, n_agents),
        fam=np.arange(n_agents) % n_fam,
        pi=pi,
        m=m,
    )
