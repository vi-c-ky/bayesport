# bayesport

**Bayesian Portfolio Optimisation Engine**

A production-quality quant-finance library implementing four portfolio optimisation
paradigms — classical Markowitz, Black-Litterman, full Bayesian MCMC, and Robust
optimisation — with walk-forward backtesting, factor risk decomposition, CVaR
optimisation, and stress testing.

Built to demonstrate rigorous quantitative research skills targeting roles at
Goldman Sachs, JPMorgan, BlackRock, and similar firms.

---

## Quick Start

```bash
pip install -e ".[dev]"
```

```python
from bayesport.data.fetcher import PriceDataFetcher, DEFAULT_TICKERS
from bayesport.data.preprocessor import ReturnPreprocessor
from bayesport.models.black_litterman import BlackLittermanModel
import numpy as np, pandas as pd

# Fetch data
fetcher = PriceDataFetcher()
prices  = fetcher.fetch(DEFAULT_TICKERS, "2018-01-01", "2023-12-31")

# Compute returns and covariance
prep    = ReturnPreprocessor()
returns = prep.compute_returns(prices)
Sigma   = prep.estimate_covariance(returns, method="ledoit_wolf") * 252

# Black-Litterman with a view that NVDA returns 25%
n      = len(prices.columns)
mkt_w  = pd.Series(np.ones(n)/n, index=prices.columns)
bl     = BlackLittermanModel(Sigma, mkt_w)
from bayesport.models.black_litterman import View
pw     = bl.optimise(views=[View("absolute", ["NVDA"], 0.25, confidence=0.8)])
print(pw.weights.sort_values(ascending=False).head())
```

---

## Architecture

```
bayesport/
├── data/
│   ├── fetcher.py          # Yahoo Finance + disk cache
│   ├── preprocessor.py     # Log/simple returns, 5 covariance estimators
│   └── factors.py          # Fama-French 3- and 5-factor data
│
├── models/
│   ├── markowitz.py        # Classic MVO (CVXPY)
│   ├── black_litterman.py  # Bayesian update of equilibrium returns
│   ├── bayesian.py         # Full MCMC (PyMC / NUTS) over μ and Σ
│   └── robust.py           # Ellipsoidal-set robust optimisation
│
├── risk/
│   ├── cvar.py             # CVaR via Rockafellar-Uryasev LP
│   ├── factor_model.py     # Systematic / idiosyncratic decomposition
│   └── stress_test.py      # Historical (GFC, COVID) + hypothetical shocks
│
├── optimisation/
│   ├── solver.py           # CVXPY QP wrapper
│   ├── rebalancer.py       # Transaction-cost-aware rebalancing
│   └── efficient_frontier.py
│
├── backtesting/
│   ├── engine.py           # Walk-forward, expanding window
│   ├── metrics.py          # Sharpe, Sortino, CVaR, Alpha, IR, …
│   └── benchmark.py        # Equal-weight and market-cap comparisons
│
└── viz/
    ├── frontier_viz.py
    ├── risk_viz.py
    └── backtest_viz.py
```

---

## Key Design Decisions

### Covariance Estimation
The sample covariance matrix with 30 assets and 252 observations has a condition
number ~1000× that of the Ledoit-Wolf estimator.  All models default to
Ledoit-Wolf shrinkage.

### Black-Litterman
Prior: `μ_implied = δ Σ w_market` (market equilibrium).
Posterior: standard Bayesian conjugate update with Gaussian views.
Omega (view uncertainty) is set proportional to prior variance × (1/confidence - 1).

### Full Bayesian (PyMC)
- Prior on μ: N(μ_BL, 0.02/√252) per asset
- Prior on Σ: LKJCholeskyCov(η=2) with HalfNormal(0.15/√252) marginals
- Posterior: 2000 NUTS draws × 2 chains
- Allocation distribution: 500 max-Sharpe portfolios from posterior draws

### Robust Optimisation
Solves: max w'μ - κ ‖Θ^{1/2}w‖₂ - λ w'Σw
where Θ = Σ/T (asymptotic sampling uncertainty in μ).
κ sweeps from 0 (classical MVO) to 3 (near-min-variance).

### Walk-Forward Backtesting
Expanding window: train on all data up to T, test on [T, T+63] (quarterly).
Transaction costs: 10bps per unit of two-way turnover, deducted on rebalance day.

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Example Output

Markowitz efficient frontier and the weight-instability finding from `01_markowitz_baseline.ipynb`, computed with this repo's own `ReturnPreprocessor` / `MarkowitzOptimiser` / CVXPY (CLARABEL) pipeline.

**Data note:** Yahoo Finance is unreachable from the environment this was generated in, so the prices behind this figure are synthetic — a 30-asset factor model (sector loadings + regime-shifting drift) built to match the real `DEFAULT_TICKERS` universe's sector composition, not live market data. `PriceDataFetcher` still fetches real Yahoo Finance data when network access is available.

On this synthetic 10-year sample, the full-sample max-Sharpe portfolio returns 16.3% at 15.5% volatility (Sharpe 0.79). The right panel re-runs the same max-Sharpe optimisation on 2/3/5/10-year training windows: the top holdings and their weights shift substantially between windows — the instability the notebook's own "Key Insight" describes.

![Efficient frontier and Markowitz weight instability across training-window length](bayesport_frontier.png)

---

## Notebooks

| # | Topic | Key Insight |
|---|-------|-------------|
| 01 | Markowitz Baseline | Ill-conditioned covariance → unstable weights |
| 02 | Bayesian Estimation | Classical MVO gives false precision; Bayesian shows true uncertainty |
| 03 | Black-Litterman | Equilibrium prior produces stable, diversified portfolios |
| 04 | Robust Optimisation | κ-sweep: robustness–performance tradeoff |
| 05 | Backtest Comparison | **BL and Robust outperform Markowitz out-of-sample** |

Run notebooks in order from the `notebooks/` directory:

```bash
jupyter lab notebooks/
```

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| numpy | ≥1.24 | Numerical core |
| pandas | ≥2.0 | Time-series data |
| scipy | ≥1.11 | Statistics |
| cvxpy | ≥1.4 | Convex optimisation (CLARABEL solver) |
| pymc | ≥5.0 | Bayesian inference (NUTS) |
| scikit-learn | ≥1.3 | Ledoit-Wolf, OAS covariance estimators |
| yfinance | ≥0.2 | Market data |
| matplotlib | ≥3.7 | Visualisation |
| arviz | ≥0.16 | MCMC diagnostics |

---

## Universe

Default: 30 large-cap US equities across sectors, 2010–2024.

```python
['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'NVDA', 'BRK-B', 'JPM',
 'JNJ', 'UNH', 'XOM', 'CVX', 'PG', 'KO', 'PEP', 'WMT', 'HD', 'MCD',
 'BA', 'CAT', 'GE', 'MMM', 'NEE', 'DUK', 'PFE', 'MRK', 'ABBV',
 'VZ', 'T', 'INTC']
```
