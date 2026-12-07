"""Central configuration for the regime-switching portfolio pipeline.

Data-availability note
-----------------------
The backtest window is constrained by the shortest history among the four
instruments, not by the ``START``/``END`` dates below. ``GILT5YBEES.NS``
(Nippon India ETF Nifty 5 yr Benchmark G-Sec) launched on 2021-04-05 — it
simply has no earlier price history under this ticker, on Yahoo Finance or
anywhere else. Requesting data from 2010 and joining on the intersection of
all four series (``pandas.DataFrame.join(how="inner")``) therefore silently
truncates the effective backtest to ~2021-2024 (roughly 975 trading days).

This is documented here explicitly, rather than left for a user to discover
by noticing the joined DataFrame is shorter than expected.
"""

from __future__ import annotations

START = "2010-01-01"
END = "2024-12-31"

ASSETS = {"EQUITY": "^NSEI", "GOLD": "GOLDBEES.NS", "BOND": "GILT5YBEES.NS"}
VIX = "^INDIAVIX"

# BOND (GILT5YBEES.NS) inception date — the true start of usable joint history.
BOND_INCEPTION = "2021-04-05"

# Walk-forward split parameters.
# A 126-day test window (the original choice) only yields 2-3 folds over the
# ~975 trading days actually available post-BOND_INCEPTION. Reducing the test
# window to 63 days (~1 trading quarter) yields 7 folds instead, which gives
# a meaningfully larger and more diverse set of out-of-sample regime/turnover
# observations without changing anything else about the method.
MIN_TRAIN = 504
TEST_WINDOW = 63
MAX_SPLITS = 12  # upper bound only; actual fold count is capped by data length

TC_BPS = 7  # one-way transaction cost, in basis points
HYSTERESIS_BAND = 0.01

LAM_BULL = 3.0
LAM_BEAR = 8.0

RANDOM_SEED = 42
