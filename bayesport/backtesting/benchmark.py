"""Benchmark comparison: equal-weight and market-cap-weight portfolios."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import BacktestMetrics


class BenchmarkComparator:
    """
    Compare a strategy to standard passive benchmarks.

    Benchmarks
    ----------
    equal_weight   : 1/N across all assets, rebalanced daily (frictionless)
    market_cap     : cap-weighted, if market_caps provided
    """

    def __init__(
        self,
        returns: pd.DataFrame,
        market_caps: pd.Series | None = None,
        risk_free_rate: float = 0.04,
    ) -> None:
        self.returns = returns
        self.market_caps = market_caps
        self.rf = risk_free_rate
        self._metrics = BacktestMetrics(risk_free_rate=risk_free_rate)

    # ------------------------------------------------------------------
    # Benchmark returns
    # ------------------------------------------------------------------

    def equal_weight_returns(self) -> pd.Series:
        n = len(self.returns.columns)
        w = np.ones(n) / n
        return (self.returns @ w).rename("equal_weight")

    def market_cap_weight_returns(self) -> pd.Series:
        if self.market_caps is None:
            raise ValueError("market_caps required for cap-weighted benchmark.")
        w = self.market_caps.reindex(self.returns.columns, fill_value=0.0)
        w = w / w.sum()
        return (self.returns @ w).rename("market_cap_weight")

    # ------------------------------------------------------------------
    # Comparison table
    # ------------------------------------------------------------------

    def compare(
        self,
        portfolio_returns: pd.Series,
        name: str = "strategy",
    ) -> pd.DataFrame:
        """Return a DataFrame comparing strategy vs benchmarks on all metrics."""
        ew = self.equal_weight_returns()

        comparisons: dict[str, dict] = {}
        for label, ret in [(name, portfolio_returns), ("equal_weight", ew)]:
            common = ret.index.intersection(ew.index)
            comparisons[label] = self._metrics.compute_all(
                ret[common], benchmark_returns=ew[common]
            )

        if self.market_caps is not None:
            mw = self.market_cap_weight_returns()
            common = mw.index.intersection(ew.index)
            comparisons["market_cap_weight"] = self._metrics.compute_all(
                mw[common], benchmark_returns=ew[common]
            )

        return pd.DataFrame(comparisons).T
