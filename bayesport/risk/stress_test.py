"""Historical and hypothetical scenario stress testing."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


HISTORICAL_SCENARIOS: dict[str, tuple[str, str]] = {
    "gfc_2008": ("2008-09-01", "2009-03-31"),
    "covid_crash": ("2020-02-19", "2020-03-23"),
    "dot_com_bust": ("2000-03-10", "2002-10-09"),
    "rate_shock_2022": ("2022-01-01", "2022-12-31"),
}

HYPOTHETICAL_SCENARIOS: dict[str, dict[str, float]] = {
    "equity_crash_30pct": {"equity_shock": -0.30, "bond_shock": 0.05},
    "rate_spike_200bp": {"rate_sensitive_shock": -0.15},
    "tech_selloff_40pct": {"tech_shock": -0.40, "other_shock": -0.05},
}


@dataclass
class ScenarioResult:
    scenario_name: str
    portfolio_return: float  # cumulative return over scenario period
    worst_day: float         # worst single-day return
    max_drawdown: float      # peak-to-trough (negative)
    var_95: float            # 5th-percentile daily loss (positive = loss)
    cvar_95: float           # expected loss beyond 5th percentile


class StressTester:
    """Evaluate portfolio under historical crisis periods and hypothetical shocks."""

    def __init__(self, returns: pd.DataFrame) -> None:
        self.returns = returns
        self.tickers = returns.columns.tolist()

    # ------------------------------------------------------------------
    # Historical scenarios
    # ------------------------------------------------------------------

    def run_historical(
        self, weights: pd.Series, scenario_name: str
    ) -> ScenarioResult:
        """Compute portfolio performance during a named historical crisis."""
        if scenario_name not in HISTORICAL_SCENARIOS:
            raise ValueError(
                f"Unknown scenario '{scenario_name}'. "
                f"Available: {list(HISTORICAL_SCENARIOS)}"
            )
        start, end = HISTORICAL_SCENARIOS[scenario_name]
        mask = (self.returns.index >= start) & (self.returns.index <= end)
        window = self.returns.loc[mask]

        if window.empty:
            raise ValueError(
                f"No return data for {scenario_name} ({start} – {end}). "
                "Ensure prices span that period."
            )

        w = self._align_weights(weights, window.columns)
        port_ret = window @ w
        return self._stats(scenario_name, port_ret)

    # ------------------------------------------------------------------
    # Hypothetical scenarios
    # ------------------------------------------------------------------

    def run_hypothetical(
        self,
        weights: pd.Series,
        scenario: dict[str, float],
        scenario_name: str = "hypothetical",
    ) -> ScenarioResult:
        """
        Apply additive shocks to the most recent 252 days and evaluate.

        Shock keys:
            equity_shock         : applied uniformly to all assets
            tech_shock           : applied to AAPL, MSFT, GOOGL, AMZN, META, NVDA
            rate_sensitive_shock : applied to NEE, DUK, T, VZ
            other_shock          : applied to everything else
        """
        tech = {"AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA"}
        rate_sensitive = {"NEE", "DUK", "T", "VZ"}

        recent = self.returns.iloc[-252:].copy()
        w = self._align_weights(weights, recent.columns)

        for shock_type, shock_val in scenario.items():
            if shock_type == "equity_shock":
                recent = recent + shock_val / 252  # daily equivalent
            elif shock_type == "tech_shock":
                cols = [c for c in recent.columns if c in tech]
                recent[cols] = recent[cols] + shock_val / 252
            elif shock_type == "rate_sensitive_shock":
                cols = [c for c in recent.columns if c in rate_sensitive]
                recent[cols] = recent[cols] + shock_val / 252
            elif shock_type == "other_shock":
                other = [c for c in recent.columns if c not in tech | rate_sensitive]
                recent[other] = recent[other] + shock_val / 252
            elif shock_type == "bond_shock":
                pass  # bonds not in our equity universe

        port_ret = recent @ w
        return self._stats(scenario_name, port_ret)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _align_weights(self, weights: pd.Series, columns: pd.Index) -> pd.Series:
        common = [t for t in self.tickers if t in weights.index and t in columns]
        w = weights[common]
        return w / w.sum()

    def _stats(self, name: str, port_ret: pd.Series) -> ScenarioResult:
        cum = (1 + port_ret).cumprod()
        dd = (cum - cum.cummax()) / cum.cummax()

        vals = np.sort(port_ret.values)
        k = max(int(np.floor(0.05 * len(vals))), 1)
        var_95 = float(-vals[k])
        cvar_95 = float(-vals[:k].mean())

        return ScenarioResult(
            scenario_name=name,
            portfolio_return=float(cum.iloc[-1] - 1),
            worst_day=float(port_ret.min()),
            max_drawdown=float(dd.min()),
            var_95=var_95,
            cvar_95=cvar_95,
        )
