"""Regime-conditional portfolio optimization (long-only, fully invested)."""

from __future__ import annotations

import cvxpy as cp
import numpy as np
import pandas as pd

from .config import LAM_BEAR, LAM_BULL


def robust_mu_cov(hist: pd.DataFrame, shrink: float = 0.05):
    """Shrink the sample mean toward zero to reduce estimation noise.

    `shrink` multiplies the raw sample mean (not a full Ledoit-Wolf style
    shrinkage of the covariance) — a simple, explicit way to acknowledge
    that trailing-63-day mean returns are a very noisy estimator of expected
    returns, without resorting to an opaque black-box estimator.
    """
    mu = hist.mean().values * shrink
    cov = hist.cov().values
    return mu, cov


def optimize_weights(
    mu: np.ndarray,
    cov: np.ndarray,
    regime: str,
    lam_bull: float = LAM_BULL,
    lam_bear: float = LAM_BEAR,
) -> np.ndarray:
    """Solve for regime-conditional optimal weights.

    - Crisis: minimum-variance (ignore expected returns entirely).
    - Bull: mean-variance with low risk aversion (lam_bull).
    - Bear: mean-variance with high risk aversion (lam_bear) — same objective
      family as Bull, just more risk-averse, not a different objective.

    All regimes are long-only (w >= 0) and fully invested (sum(w) == 1).
    """
    n = len(mu)
    w = cp.Variable(n)
    cons = [w >= 0, cp.sum(w) == 1]
    if regime == "Crisis":
        obj = cp.Minimize(cp.quad_form(w, cov))
    elif regime == "Bull":
        obj = cp.Maximize(mu @ w - lam_bull * cp.quad_form(w, cov))
    elif regime == "Bear":
        obj = cp.Maximize(mu @ w - lam_bear * cp.quad_form(w, cov))
    else:
        raise ValueError(f"unknown regime: {regime}")
    cp.Problem(obj, cons).solve(solver=cp.OSQP)
    w_clipped = np.clip(w.value, 0, None)
    return w_clipped / w_clipped.sum()
