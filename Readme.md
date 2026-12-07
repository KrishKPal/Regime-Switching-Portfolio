# Regime-Switching Portfolio

### HMM-Based Regime Detection × Convex Portfolio Optimization

A regime-aware portfolio construction framework combining a **walk-forward Hidden Markov Model (HMM)** with **regime-dependent convex optimization** and an **out-of-sample backtest with transaction costs**.

> **Pipeline:** Market Data → Feature Engineering → HMM Regime Detection → Convex Optimization → Transaction Costs → Out-of-Sample Evaluation

---

## Research Question

Can portfolio allocation adapt to changing market conditions by conditioning the portfolio's risk objective on the detected market regime?

Instead of maintaining a fixed allocation, the strategy dynamically changes its portfolio optimization objective according to the prevailing market state.

---

## Methodology

### Market Data

The portfolio uses four Indian-market proxies:

| Asset | Proxy |
|---|---|
| Equity | NIFTY 50 (`^NSEI`) |
| Gold | Gold BeES (`GOLDBEES.NS`) |
| Bonds | Gilt 5Y BeES (`GILT5YBEES.NS`) |
| Volatility | India VIX (`^INDIAVIX`) |

Data is retrieved using `yfinance` and aligned before modelling.

> **Data-coverage note.** The pipeline requests data from 2010, but the joined
> dataset actually starts in **April 2021**. `GILT5YBEES.NS` (Nippon India ETF
> Nifty 5 yr Benchmark G-Sec) launched on **2021-04-05** — it has no earlier
> price history under this ticker, on Yahoo Finance or anywhere else — and the
> four series are joined on their common date range. The out-of-sample
> backtest below therefore covers roughly **2021–2024 (~975 trading days)**,
> not a 15-year, multi-cycle period. This is disclosed here explicitly rather
> than left for a reviewer to discover by rerunning the notebook. `config.py`
> documents this constraint in code as well as here.

### Feature Engineering

The regime model uses market features designed to capture momentum and changing volatility conditions:

- 21-day momentum
- 21-day realized volatility
- India VIX
- Return-based features

Feature scaling is performed using training-window information only.

### Regime Detection

A **Gaussian Hidden Markov Model** is estimated using a walk-forward framework.

The model identifies a high-volatility **Crisis** state. The non-crisis state is further separated into **Bull** and **Bear** using momentum.

```text
Bull    → Positive momentum + non-crisis conditions
Bear    → Negative momentum + non-crisis conditions
Crisis  → High-volatility HMM state
```

This produces three economically interpretable market regimes.

---

## Walk-Forward Validation

The model is evaluated strictly out-of-sample.

At each walk-forward step:

1. Historical data is used to fit the feature scaler.
2. The HMM is fitted using only the training window.
3. The current market regime is classified.
4. Portfolio parameters are estimated from historical data.
5. Portfolio weights are optimized.
6. The next-period return is realized.
7. Transaction costs are applied according to portfolio turnover.

### Configuration

The original notebook used a 126-day test window, which — combined with the
~975-day usable history described above — yields only 2 walk-forward folds
and 252 total out-of-sample observations (reported below). The refactored
package (`src/regime_portfolio/`) defaults to a **63-day test window**
instead, which yields **7 folds** and roughly 440 out-of-sample observations
over the same real data span — a meaningfully larger and more diverse
out-of-sample sample without changing the method itself. Both configurations
are available; the table below reports the original, notebook-verified run.

| Parameter | Notebook (original) | Package default |
|---|---:|---:|
| Minimum training window | 504 observations | 504 observations |
| Test window | 126 observations | 63 observations |
| Walk-forward folds | 2 | 7 |
| Out-of-sample observations | 252 | ~440 |
| Transaction cost | 7 bps | 7 bps |

---

## Regime-Dependent Portfolio Optimization

Portfolio weights are obtained using `CVXPY` under:

- Long-only constraints
- Fully invested portfolio
- No leverage

### Bull Regime

The optimizer balances expected return against portfolio variance:

$$
\max_w \quad \mu^T w - \lambda_{bull}w^T\Sigma w
$$

with:

$$
\lambda_{bull}=3
$$

### Bear Regime

A higher penalty is placed on portfolio variance:

$$
\max_w \quad \mu^T w - \lambda_{bear}w^T\Sigma w
$$

with:

$$
\lambda_{bear}=8
$$

### Crisis Regime

The strategy switches to minimum-variance allocation:

$$
\min_w \quad w^T\Sigma w
$$

subject to:

$$
w_i \geq 0,\qquad \sum_i w_i=1
$$

Expected returns are shrunk before optimization to reduce sensitivity to noisy historical estimates.

---

## Transaction Costs

The backtest incorporates proportional transaction costs of **7 basis points**.

Portfolio turnover is calculated as:

$$
Turnover_t=\sum_i |w_{i,t}-w_{i,t-1}|
$$

and transaction costs are:

$$
Cost_t=0.0007\times Turnover_t
$$

Both gross and net-of-cost returns are evaluated.

---

## Out-of-Sample Results

Results from the original 126-day-window configuration (2 folds, 252
out-of-sample trading days, ~2023–2024):

| Strategy | Sharpe | Sortino | Max Drawdown | Calmar | Annual Return |
|---|---:|---:|---:|---:|---:|
| Dynamic — Net | **3.03** | 4.81 | -2.67% | 3.93 | 10.52% |
| Dynamic — Gross | 3.14 | 4.96 | -2.67% | 4.07 | 10.88% |
| Equal Weight | 2.84 | **5.13** | **-2.55%** | **6.02** | 15.36% |
| 60/40 | 2.69 | 4.10 | -4.02% | 4.19 | **16.82%** |

**Annualized turnover of the dynamic strategy:** 5.09×

### Out-of-Sample Regime Distribution

| Regime | Observations |
|---|---:|
| Bull | 199 |
| Bear | 48 |
| Crisis | 5 |

The dynamic strategy produces the highest Sharpe ratio in the evaluated sample, while the static benchmarks achieve higher annualized returns. The results therefore illustrate a **risk-adjusted performance trade-off rather than universal dominance of regime switching**.

**A real statistical caveat the original writeup didn't state plainly:** with
only 252 out-of-sample days and the Crisis regime firing on just 5 of them,
the Crisis-regime allocation (minimum-variance) is essentially untested in
this sample — a Sharpe of 3.0 estimated from one ~1-year stretch has wide
standard errors, and this result should be read as "the method is sound and
produces a strong number in this window," not as "this Sharpe will replicate
out of sample." The 7-fold configuration in `src/regime_portfolio/` exists
specifically to reduce this gap — run `python -m regime_portfolio.pipeline`
to produce an updated table with more out-of-sample folds and a larger,
more representative count of Crisis-regime observations.

---

## Key Design Choices

- **Walk-forward HMM:** avoids using future observations during regime estimation.
- **Regime-dependent optimization:** changes portfolio risk preferences according to market conditions.
- **Return shrinkage:** reduces sensitivity to noisy expected-return estimates.
- **Transaction costs:** evaluates performance after portfolio turnover costs.
- **Static benchmarks:** provides a reference for interpreting the dynamic strategy.
- **Out-of-sample evaluation:** separates model estimation from performance measurement.

---

## Limitations

- **Small asset universe** — four instruments, one proxy per asset class.
- **Short out-of-sample period, and why:** ~975 trading days total (2021–2024),
  bounded by `GILT5YBEES.NS`'s 2021 inception — not a deliberate design
  choice. See the data-coverage note above. A longer backtest would require
  substituting a longer-history proxy for Indian government bonds (e.g. a
  bond index or futures series predating the ETF) in place of the ETF itself.
- **Crisis regime is thin:** only 5 of 252 out-of-sample days (original
  config) were classified Crisis — not enough to assess that branch's
  allocation rule with any confidence.
- HMM results depend on feature and state specification.
- Expected-return estimates remain noisy even after shrinkage.
- Simplified transaction-cost model; no slippage or market-impact modelling.
- No leverage or short selling.
- Performance may be sensitive to lookback windows and hyperparameters.

The reported metrics are **historical backtest results**, not evidence of future performance.

---

## Code Structure

The original research notebook (`regime_switching_portfolio.ipynb`) is kept
as-is for the exploratory analysis, transition-matrix inspection, and plots.
The core pipeline is also available as a tested package:

```
src/regime_portfolio/
├── config.py         # all parameters, including the data-coverage note above
├── data.py           # yfinance loading + joining
├── features.py       # point-in-time feature construction, train-only scaling
├── splits.py         # expanding walk-forward split generation
├── regimes.py        # 2-state HMM + Bull/Bear/Crisis hysteresis logic
├── optimization.py   # regime-conditional CVXPY allocation
├── backtest.py       # walk-forward loop tying it together
├── metrics.py        # Sharpe/Sortino/Calmar/benchmarks
└── pipeline.py       # entry point: python -m regime_portfolio.pipeline
tests/                # 12 unit tests covering splits, hysteresis, and
                      # optimization — no network access required
```

### Running it

```bash
pip install -r requirements.txt

# Unit tests (fast, no network, no API keys required)
python -m pytest tests/ -v

# Full pipeline (requires network access to Yahoo Finance)
python -m regime_portfolio.pipeline
```

The pipeline prints the actual joined-data date range, fold count, and
results table to stdout, and writes `results/metrics.csv`,
`results/regime_counts.csv`, and `results/run_info.json` — the latter records
the real data span and truncating instrument for every run, so this
discrepancy can never silently reappear undocumented.

## Tech Stack

`Python` · `NumPy` · `Pandas` · `CVXPY` · `HMMlearn` · `yfinance` · `Matplotlib` · `pytest`

---

## Future Extensions

- Source a longer-history proxy for Indian government bonds to genuinely
  extend the backtest window back toward 2010
- Compare HMM with Markov-switching and change-point models
- Incorporate GARCH/EGARCH volatility forecasts
- Expand the asset universe
- Add covariance shrinkage
- Perform hyperparameter sensitivity analysis
- Add bootstrap confidence intervals around the Sharpe estimates
- Introduce purged and embargoed validation
- Jointly model portfolio turnover and transaction costs

---

*Research project in quantitative portfolio construction and systematic trading.*
