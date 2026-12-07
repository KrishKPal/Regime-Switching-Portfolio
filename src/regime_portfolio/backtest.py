"""Walk-forward backtest with regime-conditional rebalancing and transaction costs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ASSETS, TC_BPS
from .features import zscore_train_only
from .optimization import optimize_weights, robust_mu_cov
from .regimes import fit_hmm, label_states, next_regime


def run_backtest(
    rets: pd.DataFrame,
    feats: pd.DataFrame,
    splits,
    tc_bps: float = TC_BPS,
    apply_costs: bool = True,
    band: float = 0.01,
):
    """Run the walk-forward backtest.

    At each split, the HMM is refit on the training fold ONLY (no model ever
    sees data from its own or a later test window). Within each test window,
    feature scaling for the current day also uses only that fold's training
    statistics (`zscore_train_only`), so there is no lookahead in either the
    regime classification or the inputs to it. Rebalancing (and its
    transaction cost) only happens when the realized regime changes.
    """
    asset_rets = rets[list(ASSETS.keys())]
    w_prev = np.ones(asset_rets.shape[1]) / asset_rets.shape[1]
    prev_regime = None
    port_rets, regime_log, turnover_log = [], [], []

    for train_idx, test_idx in splits:
        X_train = zscore_train_only(feats.iloc[train_idx], feats.iloc[train_idx]).values
        model = fit_hmm(X_train)
        _, mapping, _ = label_states(model, X_train, feats.iloc[train_idx])

        for t in test_idx:
            X_t = zscore_train_only(feats.iloc[train_idx], feats.iloc[[t]]).values
            base_regime = mapping[model.predict(X_t)[0]]
            regime = next_regime(prev_regime, base_regime, feats.iloc[t]["mom_21"], band)

            if regime != prev_regime:
                hist = asset_rets.iloc[max(0, t - 63) : t]
                mu, cov = robust_mu_cov(hist)
                w = optimize_weights(mu, cov, regime)
            else:
                w = w_prev

            turnover = np.abs(w - w_prev).sum()
            cost = turnover * tc_bps / 1e4 if apply_costs else 0.0
            day_ret = float(asset_rets.iloc[t].values @ w) - cost

            port_rets.append((asset_rets.index[t], day_ret))
            regime_log.append((asset_rets.index[t], regime))
            turnover_log.append((asset_rets.index[t], turnover))

            w_prev = w
            prev_regime = regime

    pr = pd.Series(dict(port_rets)).sort_index()
    rg = pd.Series(dict(regime_log)).sort_index()
    tn = pd.Series(dict(turnover_log)).sort_index()
    return pr, rg, tn
