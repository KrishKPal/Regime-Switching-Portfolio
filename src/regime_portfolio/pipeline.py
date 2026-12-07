"""End-to-end pipeline: data -> features -> walk-forward backtest -> results.

Run as a script: `python -m regime_portfolio.pipeline`
Writes `results/metrics.csv` and `results/regime_counts.csv`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .backtest import run_backtest
from .data import load_dataset, simple_returns
from .features import make_features
from .metrics import benchmarks, metrics
from .splits import expanding_splits

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def main() -> pd.DataFrame:
    np.random.seed(config.RANDOM_SEED)

    data = load_dataset(config.START, config.END)
    actual_start = data.index.min()
    actual_end = data.index.max()

    rets = simple_returns(data)
    feats = make_features(rets, data[["VIX"]])

    splits = expanding_splits(len(feats))

    strat_rets, regimes, turnover = run_backtest(rets, feats, splits, apply_costs=True)
    strat_rets_gross, _, _ = run_backtest(rets, feats, splits, apply_costs=False)

    bms = benchmarks(rets, strat_rets.index)
    table = pd.DataFrame(
        {
            "Dynamic (net of costs)": metrics(strat_rets),
            "Dynamic (gross)": metrics(strat_rets_gross),
            **{k: metrics(v) for k, v in bms.items()},
        }
    ).T
    table["AnnTurnover"] = np.nan
    table.loc["Dynamic (net of costs)", "AnnTurnover"] = turnover.mean() * 252
    table.loc["Dynamic (gross)", "AnnTurnover"] = turnover.mean() * 252
    table.loc["EqualWeight", "AnnTurnover"] = 0.0
    table.loc["60/40", "AnnTurnover"] = 0.0

    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / "metrics.csv")
    regimes.value_counts().to_csv(RESULTS_DIR / "regime_counts.csv", header=["count"])

    run_info = {
        "requested_start": config.START,
        "requested_end": config.END,
        "actual_joined_start": str(actual_start.date()),
        "actual_joined_end": str(actual_end.date()),
        "n_feature_rows": len(feats),
        "n_folds": len(splits),
        "test_window_days": config.TEST_WINDOW,
        "n_out_of_sample_obs": len(strat_rets),
        "truncating_instrument": "GILT5YBEES.NS (inception 2021-04-05)",
    }
    with open(RESULTS_DIR / "run_info.json", "w") as f:
        json.dump(run_info, f, indent=2)

    print(f"Joined data span: {actual_start.date()} to {actual_end.date()} "
          f"({len(feats)} feature rows, {len(splits)} walk-forward folds)")
    print(f"Out-of-sample observations: {len(strat_rets)}")
    print("\nRegime distribution (out-of-sample):")
    print(regimes.value_counts())
    print("\nResults:")
    print(table.round(4))

    return table


if __name__ == "__main__":
    main()
