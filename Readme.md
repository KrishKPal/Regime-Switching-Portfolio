# Regime-Switching Portfolio

### HMM-Based Regime Detection x Convex Portfolio Optimization

I built this to test an idea: can a portfolio do better by changing its own risk objective depending on what kind of market it's in, instead of sticking to one fixed allocation? The approach combines a walk-forward Hidden Markov Model that detects the market regime with convex optimization that picks different weights depending on which regime it finds, then backtests the whole thing out-of-sample with transaction costs included.

> **Pipeline:** Market Data -> Feature Engineering -> HMM Regime Detection -> Convex Optimization -> Transaction Costs -> Out-of-Sample Evaluation

---

## The question I was asking

Can portfolio allocation adapt to changing market conditions if the portfolio's risk objective is conditioned on the regime it detects? Instead of keeping one fixed allocation the whole time, the strategy changes its optimization objective depending on the prevailing market state.

---

## How it works

### Market data

I used four Indian market proxies:

| Asset | Proxy |
|---|---|
| Equity | NIFTY 50 (`^NSEI`) |
| Gold | Gold BeES (`GOLDBEES.NS`) |
| Bonds | Gilt 5Y BeES (`GILT5YBEES.NS`) |
| Volatility | India VIX (`^INDIAVIX`) |

I pull this with `yfinance` and align it before modelling.

**A note on the date range:** I originally set this up to pull data from 2010, but the actual backtest ends up covering only April 2021 onward (about 975 trading days). The reason is `GILT5YBEES.NS`, the bond ETF. It only launched on 2021-04-05, so there's no earlier price history for it anywhere, and since I join all four series together, everything gets cut down to the period they all share. I'm calling this out here explicitly rather than letting it be a surprise if someone reruns the notebook and gets a shorter window than the code seems to promise. `config.py` has the same note.

### Features

I used market features meant to capture momentum and changing volatility conditions:

- 21-day momentum
- 21-day realized volatility
- India VIX
- Return-based features

Feature scaling only uses information from the training window, nothing from the future.

### Regime detection

I fit a Gaussian Hidden Markov Model using a walk-forward setup. It identifies a high-volatility Crisis state, and I split the non-crisis state into Bull and Bear using momentum.

```text
Bull    -> Positive momentum, non-crisis conditions
Bear    -> Negative momentum, non-crisis conditions
Crisis  -> High-volatility HMM state
```

That gives three regimes that are easy to reason about economically.

---

## Walk-forward validation

I evaluate this strictly out-of-sample. At each step:

1. I fit the feature scaler on historical data only.
2. I fit the HMM using only the training window.
3. I classify the current market regime.
4. I estimate portfolio parameters from historical data.
5. I optimize portfolio weights.
6. The next period's return plays out.
7. I apply transaction costs based on how much the portfolio turned over.

### Configuration

My original notebook used a 126-day test window, and combined with the roughly 975 days of history I actually have, that only gives 2 walk-forward folds and 252 out-of-sample days total (that's the run reported below). I later changed the default in the package version (`src/regime_portfolio/`) to a 63-day test window, which gets 7 folds and roughly 440 out-of-sample days out of the same data. Same method, just a split that uses the available history more fully. Both configs still work. The results table below is from the original run.

| Parameter | Notebook (original) | Package default |
|---|---:|---:|
| Minimum training window | 504 observations | 504 observations |
| Test window | 126 observations | 63 observations |
| Walk-forward folds | 2 | 7 |
| Out-of-sample observations | 252 | ~440 |
| Transaction cost | 7 bps | 7 bps |

---

## Regime-dependent portfolio optimization

I get portfolio weights from `CVXPY`, under these constraints:

- Long-only
- Fully invested
- No leverage

### Bull regime

The optimizer balances expected return against portfolio variance:

$$
\max_w \quad \mu^T w - \lambda_{bull}w^T\Sigma w
$$

with:

$$
\lambda_{bull}=3
$$

### Bear regime

I put a higher penalty on variance here:

$$
\max_w \quad \mu^T w - \lambda_{bear}w^T\Sigma w
$$

with:

$$
\lambda_{bear}=8
$$

### Crisis regime

I switch to minimum-variance allocation:

$$
\min_w \quad w^T\Sigma w
$$

subject to:

$$
w_i \geq 0,\qquad \sum_i w_i=1
$$

I shrink expected returns before optimizing so the portfolio isn't too sensitive to noisy historical estimates.

---

## Transaction costs

The backtest charges proportional transaction costs of 7 basis points. Turnover is:

$$
Turnover_t=\sum_i |w_{i,t}-w_{i,t-1}|
$$

and cost is:

$$
Cost_t=0.0007\times Turnover_t
$$

I report both gross and net-of-cost returns.

---

## Out-of-sample results

Results from the original 126-day-window configuration (2 folds, 252 out-of-sample trading days, roughly 2023 to 2024):

| Strategy | Sharpe | Sortino | Max Drawdown | Calmar | Annual Return |
|---|---:|---:|---:|---:|---:|
| Dynamic, net | **3.03** | 4.81 | -2.67% | 3.93 | 10.52% |
| Dynamic, gross | 3.14 | 4.96 | -2.67% | 4.07 | 10.88% |
| Equal Weight | 2.84 | **5.13** | **-2.55%** | **6.02** | 15.36% |
| 60/40 | 2.69 | 4.10 | -4.02% | 4.19 | **16.82%** |

Annualized turnover of the dynamic strategy: 5.09x

### Out-of-sample regime distribution

| Regime | Observations |
|---|---:|
| Bull | 199 |
| Bear | 48 |
| Crisis | 5 |

The dynamic strategy comes out with the best Sharpe ratio in this sample, but the static benchmarks actually end up with higher raw annual returns. So this isn't a case of regime switching dominating across the board. It's a risk-adjusted trade-off, and I think that's the honest way to read it.

One thing worth being upfront about: with only 252 out-of-sample days, and Crisis only firing on 5 of them, I don't think the Crisis-regime allocation has really been tested here. A Sharpe of 3.0 from roughly one year of data has wide error bars. I'd treat this as "the approach works and produces a strong number in this window," not "expect this Sharpe to hold up going forward." That's exactly why I added the 7-fold config in `src/regime_portfolio/`. Run `python -m regime_portfolio.pipeline` to get an updated table with more out-of-sample folds and a better sample of Crisis-regime days.

---

## Key design choices

- **Walk-forward HMM:** avoids using future observations during regime estimation.
- **Regime-dependent optimization:** changes portfolio risk preferences according to market conditions.
- **Return shrinkage:** reduces sensitivity to noisy expected-return estimates.
- **Transaction costs:** evaluates performance after accounting for portfolio turnover.
- **Static benchmarks:** gives me a reference point for interpreting the dynamic strategy.
- **Out-of-sample evaluation:** keeps model estimation separate from performance measurement.

---

## Limitations

- Small asset universe, just four instruments, one per asset class.
- Short out-of-sample period (about 975 trading days, 2021 to 2024), and it's not by choice. It's bounded by when `GILT5YBEES.NS` started trading. To genuinely push this back toward 2010 I'd need to swap in a longer-history proxy for Indian government bonds instead of the ETF itself.
- The Crisis regime barely shows up, only 5 of 252 out-of-sample days in the original run, so I wouldn't put much weight on how well that branch's allocation actually works.
- HMM output depends on which features and how many states you give it.
- Expected-return estimates are still noisy even after shrinkage.
- The transaction-cost model is simplified. No slippage, no market impact.
- No leverage, no short selling.
- Results could shift with different lookback windows or hyperparameters.

These are historical backtest numbers, not a promise of future performance.

---

## Code structure

I kept the original notebook (`regime_switching_portfolio.ipynb`) around for the exploratory parts, the transition-matrix inspection, the plots. But I pulled the actual pipeline out into a proper package so it's testable:

```
src/regime_portfolio/
├── config.py         # all parameters, plus the date-range note above
├── data.py           # yfinance loading and joining
├── features.py       # point-in-time features, train-only scaling
├── splits.py         # walk-forward split generation
├── regimes.py        # the HMM and Bull/Bear/Crisis hysteresis logic
├── optimization.py   # regime-conditional CVXPY allocation
├── backtest.py       # the walk-forward loop
├── metrics.py        # Sharpe, Sortino, Calmar, benchmarks
└── pipeline.py        # entry point
tests/                 # unit tests for splits, hysteresis, and optimization
```

### Running it

```bash
pip install -r requirements.txt

# unit tests, fast, no network needed
python -m pytest tests/ -v

# full pipeline, needs network access to pull from Yahoo Finance
python -m regime_portfolio.pipeline
```

Running the pipeline prints the real joined-data date range and fold count, and saves `results/metrics.csv`, `results/regime_counts.csv`, and `results/run_info.json` so the actual data span is always on record, not just implied by the config.

## Built with

`Python` `NumPy` `Pandas` `CVXPY` `HMMlearn` `yfinance` `Matplotlib` `pytest`

---

## What I'd add next

- Find a longer-history proxy for Indian government bonds so the backtest can actually reach back toward 2010
- Compare the HMM against Markov-switching and change-point models
- Bring in GARCH/EGARCH volatility forecasts
- Expand the asset universe
- Add covariance shrinkage
- Run a proper hyperparameter sensitivity analysis
- Add bootstrap confidence intervals around the Sharpe estimates
- Try purged and embargoed validation
- Model portfolio turnover and transaction costs jointly

---

*A project in quantitative portfolio construction and systematic trading.*
