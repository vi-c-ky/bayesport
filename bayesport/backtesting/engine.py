"""
Walk-forward backtesting engine.

Expanding-window design: train on all data up to rebalance date T,
test on [T, T+hold]. This avoids look-ahead bias — a common flaw in
naive backtests that train on the full sample before testing.

Each rebalance period:
1. Fit model on expanding training window
2. Compute new target weights
3. Apply transaction costs on the day of rebalancing
4. Record daily portfolio returns for the hold period
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd


@dataclass
class BacktestResults:
    returns: pd.Series          # daily portfolio returns
    weights: pd.DataFrame       # portfolio weights over time
    turnover: pd.Series         # one-way turnover at each rebalance
    transaction_costs: float    # total TC paid (as fraction of portfolio)
    rebalance_dates: list       # dates when portfolio was rebalanced


_FREQ: dict[str, int] = {
    "monthly": 21,
    "quarterly": 63,
    "annually": 252,
}


class WalkForwardBacktester:
    """
    Walk-forward backtest with expanding training window.

    Parameters
    ----------
    returns              : daily return DataFrame (T × n_assets)
    model_factory        : callable(returns: pd.DataFrame) → dict with key 'weights'
    train_window_years   : minimum training window before first rebalance
    rebalance_frequency  : 'monthly', 'quarterly', or 'annually'
    transaction_cost_bps : cost per one-way trade in basis points
    """

    def __init__(
        self,
        returns: pd.DataFrame,
        model_factory: Callable[[pd.DataFrame], dict],
        train_window_years: float = 5.0,
        rebalance_frequency: str = "quarterly",
        transaction_cost_bps: float = 10.0,
    ) -> None:
        self.returns = returns
        self.model_factory = model_factory
        self.train_days = int(train_window_years * 252)
        self.hold_days = _FREQ.get(rebalance_frequency, 63)
        self.tc_rate = transaction_cost_bps / 10_000
        self.tickers = returns.columns.tolist()

    # ------------------------------------------------------------------
    # Run backtest
    # ------------------------------------------------------------------

    def run(self) -> BacktestResults:
        dates = self.returns.index
        n = len(dates)
        n_assets = len(self.tickers)

        # Start with equal weight
        current_w = pd.Series(
            np.ones(n_assets) / n_assets, index=self.tickers
        )

        all_returns: list[float] = []
        all_dates: list = []
        all_weights: list[pd.Series] = []
        rebalance_dates: list = []
        turnovers: list[float] = []
        total_tc = 0.0

        t = self.train_days
        while t < n:
            # ── Fit ─────────────────────────────────────────────────
            train_ret = self.returns.iloc[:t]
            try:
                out = self.model_factory(train_ret)
                new_w = out["weights"].reindex(self.tickers, fill_value=0.0)
                s = new_w.sum()
                if s > 1e-6:
                    new_w = new_w / s
            except Exception:
                new_w = current_w.copy()

            # ── Transaction cost ─────────────────────────────────────
            trades = (new_w - current_w).abs()
            turnover = float(trades.sum()) / 2
            tc = float(trades.sum()) * self.tc_rate
            total_tc += tc

            turnovers.append(turnover)
            rebalance_dates.append(dates[t])

            # ── Hold period ──────────────────────────────────────────
            t_end = min(t + self.hold_days, n)
            hold_ret = self.returns.iloc[t:t_end]
            hold_dates = dates[t:t_end]

            port_ret = (hold_ret @ new_w).values.tolist()
            if port_ret:
                port_ret[0] -= tc  # deduct TC on first day

            all_returns.extend(port_ret)
            all_dates.extend(hold_dates.tolist())
            all_weights.extend([new_w] * len(hold_dates))

            current_w = new_w
            t = t_end

        returns_series = pd.Series(all_returns, index=all_dates, name="portfolio")
        weights_df = pd.DataFrame(
            [w.values for w in all_weights],
            index=all_dates,
            columns=self.tickers,
        )
        turnover_series = pd.Series(
            turnovers, index=rebalance_dates, name="turnover"
        )

        return BacktestResults(
            returns=returns_series,
            weights=weights_df,
            turnover=turnover_series,
            transaction_costs=total_tc,
            rebalance_dates=rebalance_dates,
        )
