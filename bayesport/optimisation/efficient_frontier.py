"""Efficient frontier computation helpers."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class EfficientFrontierData:
    returns: np.ndarray
    volatilities: np.ndarray
    sharpe_ratios: np.ndarray
    weights: list[pd.Series]
    max_sharpe_idx: int
    min_var_idx: int

    @property
    def max_sharpe_portfolio(self):
        from bayesport.models.markowitz import PortfolioWeights
        i = self.max_sharpe_idx
        return PortfolioWeights(
            weights=self.weights[i],
            expected_return=float(self.returns[i]),
            volatility=float(self.volatilities[i]),
            sharpe_ratio=float(self.sharpe_ratios[i]),
        )

    @property
    def min_var_portfolio(self):
        from bayesport.models.markowitz import PortfolioWeights
        i = self.min_var_idx
        return PortfolioWeights(
            weights=self.weights[i],
            expected_return=float(self.returns[i]),
            volatility=float(self.volatilities[i]),
            sharpe_ratio=float(self.sharpe_ratios[i]),
        )


def compute_efficient_frontier(
    optimiser,
    n_points: int = 100,
    risk_free_rate: float = 0.04,
) -> EfficientFrontierData:
    """
    Sweep the efficient frontier from a MarkowitzOptimiser instance.

    Returns an EfficientFrontierData object with special portfolio annotations.
    """
    ef = optimiser.efficient_frontier(n_points=n_points)

    sharpes = np.array([
        (r - risk_free_rate) / v if v > 1e-10 else 0.0
        for r, v in zip(ef.returns, ef.volatilities)
    ])

    return EfficientFrontierData(
        returns=ef.returns,
        volatilities=ef.volatilities,
        sharpe_ratios=sharpes,
        weights=ef.weights,
        max_sharpe_idx=int(np.argmax(sharpes)),
        min_var_idx=int(np.argmin(ef.volatilities)),
    )
