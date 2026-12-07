"""Data loading for the regime-switching portfolio."""

from __future__ import annotations

import pandas as pd
import yfinance as yf

from .config import ASSETS, VIX


def load_close(tickers, start: str, end: str) -> pd.DataFrame:
    """Download adjusted close prices for a list of tickers."""
    raw = yf.download(list(tickers), start=start, end=end, auto_adjust=True, progress=False)[
        "Close"
    ]
    if isinstance(raw, pd.Series):
        raw = raw.to_frame()
    return raw.dropna(how="all")


def load_dataset(start: str, end: str) -> pd.DataFrame:
    """Load and join prices for all assets plus the VIX.

    The returned DataFrame's start date is governed by whichever instrument
    has the shortest history on Yahoo Finance over [start, end] — see
    ``config.py`` for why that is ``GILT5YBEES.NS`` (inception 2021-04-05) in
    the current asset set, not ``start`` itself.
    """
    px = load_close(ASSETS.values(), start, end).rename(columns={v: k for k, v in ASSETS.items()})
    vix = load_close([VIX], start, end).rename(columns={VIX: "VIX"})

    data = px.join(vix, how="inner").dropna()
    return data[list(ASSETS.keys()) + ["VIX"]]


def simple_returns(data: pd.DataFrame) -> pd.DataFrame:
    """Daily simple returns for the asset columns."""
    return data[list(ASSETS.keys())].pct_change().dropna()
