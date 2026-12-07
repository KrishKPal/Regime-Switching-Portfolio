"""Point-in-time feature construction for regime detection.

Every feature here is computed from data available strictly up to and
including the current row (rolling windows, not centered windows), so no
feature ever uses future information.
"""

from __future__ import annotations

import pandas as pd


def make_features(rets: pd.DataFrame, vix: pd.DataFrame) -> pd.DataFrame:
    """Build the feature set used for HMM regime detection.

    Parameters
    ----------
    rets : simple daily returns, must contain an 'EQUITY' column.
    vix : DataFrame with a 'VIX' column, same index frequency as rets.
    """
    eq = rets["EQUITY"]
    f = pd.DataFrame(index=rets.index)
    for w in (5, 21, 63):
        f[f"mom_{w}"] = eq.rolling(w).sum()
    for w in (5, 21):
        f[f"vol_{w}"] = eq.rolling(w).std()
    f["vix_chg"] = vix["VIX"].reindex(f.index).pct_change(5)
    f["down_vol"] = eq.where(eq < 0).rolling(21, min_periods=5).std()
    f["vix"] = vix["VIX"].reindex(f.index)
    return f.dropna()


def zscore_train_only(train: pd.DataFrame, full: pd.DataFrame) -> pd.DataFrame:
    """Standardize `full` using mean/std computed from `train` only.

    This is the one function responsible for preventing lookahead bias in
    scaling: at every walk-forward step, `train` must be restricted to the
    current training fold (see backtest.run_backtest), never the full series.
    """
    mu, sd = train.mean(), train.std()
    return (full - mu) / sd
