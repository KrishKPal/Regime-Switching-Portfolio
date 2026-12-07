import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from regime_portfolio.optimization import optimize_weights


def _toy_inputs():
    mu = np.array([0.001, 0.0005, 0.0002])
    cov = np.array(
        [
            [0.0004, 0.00005, 0.00001],
            [0.00005, 0.0001, 0.000005],
            [0.00001, 0.000005, 0.00002],
        ]
    )
    return mu, cov


def test_weights_are_long_only_and_sum_to_one():
    mu, cov = _toy_inputs()
    for regime in ("Crisis", "Bull", "Bear"):
        w = optimize_weights(mu, cov, regime)
        assert np.all(w >= -1e-8)
        assert abs(w.sum() - 1.0) < 1e-6


def test_crisis_minimizes_variance_regardless_of_mu():
    mu, cov = _toy_inputs()
    w_crisis = optimize_weights(mu, cov, "Crisis")
    # The lowest-variance asset here is the third one (cov[2,2] smallest);
    # minimum-variance should overweight it relative to an equal-weight
    # portfolio, even though it has the lowest expected return of the three.
    assert w_crisis[2] > 1 / 3


def test_bear_is_more_conservative_than_bull():
    # Higher risk aversion in Bear should not produce a riskier (higher
    # concentration in the highest-vol asset) portfolio than Bull.
    mu, cov = _toy_inputs()
    w_bull = optimize_weights(mu, cov, "Bull", lam_bull=3.0)
    w_bear = optimize_weights(mu, cov, "Bear", lam_bear=8.0)
    # Asset 0 has the highest variance (cov[0,0]) and the highest mu.
    assert w_bear[0] <= w_bull[0] + 1e-6


def test_invalid_regime_raises():
    mu, cov = _toy_inputs()
    try:
        optimize_weights(mu, cov, "NotARegime")
        assert False, "expected ValueError"
    except ValueError:
        pass
