"""Benchmark construction and performance metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ASSETS


def benchmarks(rets: pd.DataFrame, regimes_index) -> dict[str, pd.Series]:
    """Static-weight benchmarks over the same out-of-sample period."""
    a = rets[list(ASSETS.keys())].reindex(regimes_index)
    eq_w = a.mean(axis=1)
    w6040 = pd.Series({"EQUITY": 0.6, "BOND": 0.4, "GOLD": 0.0}).reindex(a.columns).fillna(0)
    return {"EqualWeight": eq_w, "60/40": a @ w6040.values}


def metrics(r: pd.Series, freq: int = 252) -> dict:
    """Annualized Sharpe, Sortino, max drawdown, Calmar, and annualized return."""
    r = r.dropna()
    ann_ret = r.mean() * freq
    ann_vol = r.std() * np.sqrt(freq)
    sharpe = ann_ret / ann_vol
    downside = r[r < 0].std() * np.sqrt(freq)
    sortino = ann_ret / downside
    curve = (1 + r).cumprod()
    dd = (curve / curve.cummax() - 1).min()
    calmar = ann_ret / abs(dd)
    return dict(Sharpe=sharpe, Sortino=sortino, MaxDD=dd, Calmar=calmar, AnnRet=ann_ret)
