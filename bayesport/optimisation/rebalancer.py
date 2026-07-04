"""Transaction-cost-aware portfolio rebalancing."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class RebalanceResult:
    new_weights: pd.Series
    turnover: float          # one-way portfolio turnover (0 – 1)
    transaction_cost: float  # fraction of portfolio value paid in costs


class Rebalancer:
    """
    Compute rebalancing trades and associated costs.

    One-way turnover = Σ |w_new - w_old| / 2  (each position traded once)
    Transaction cost = Σ |w_new - w_old| × tc_rate
    """

    def __init__(self, transaction_cost_bps: float = 10.0) -> None:
        self.tc_bps = transaction_cost_bps
        self.tc_rate = transaction_cost_bps / 10_000

    def rebalance(
        self,
        current_weights: pd.Series,
        target_weights: pd.Series,
    ) -> RebalanceResult:
        """Compute cost of moving from current to target weights."""
        union = current_weights.index.union(target_weights.index)
        curr = current_weights.reindex(union, fill_value=0.0)
        tgt = target_weights.reindex(union, fill_value=0.0)

        trades = (tgt - curr).abs()
        turnover = float(trades.sum()) / 2
        cost = float(trades.sum()) * self.tc_rate

        return RebalanceResult(
            new_weights=tgt,
            turnover=turnover,
            transaction_cost=cost,
        )

    def net_return_series(
        self,
        gross_returns: pd.Series,
        current_weights: pd.Series,
        target_weights: pd.Series,
    ) -> pd.Series:
        """Deduct one-time rebalancing cost from the first day of the hold period."""
        result = self.rebalance(current_weights, target_weights)
        adj = gross_returns.copy()
        if len(adj) > 0:
            adj.iloc[0] -= result.transaction_cost
        return adj
