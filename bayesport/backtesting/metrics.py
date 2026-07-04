"""Standard portfolio performance metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


class BacktestMetrics:
    """Compute a full suite of performance and risk metrics from daily returns."""

    def __init__(self, risk_free_rate: float = 0.04) -> None:
        self.rf = risk_free_rate

    def compute_all(
        self,
        returns: pd.Series,
        benchmark_returns: pd.Series | None = None,
    ) -> dict[str, float]:
        rf_daily = self.rf / 252

        ann_ret = float(returns.mean() * 252)
        ann_vol = float(returns.std() * np.sqrt(252))
        sharpe = (ann_ret - self.rf) / ann_vol if ann_vol > 1e-10 else 0.0

        downside_ret = returns[returns < rf_daily]
        downside_vol = downside_ret.std() * np.sqrt(252) if len(downside_ret) > 1 else 1e-10
        sortino = (ann_ret - self.rf) / downside_vol

        max_dd = self._max_drawdown(returns)
        calmar = ann_ret / abs(max_dd) if abs(max_dd) > 1e-10 else 0.0

        sorted_r = np.sort(returns.values)
        k = max(int(np.floor(0.05 * len(sorted_r))), 1)
        cvar_95 = float(-sorted_r[:k].mean())

        result: dict[str, float] = {
            "annualised_return": ann_ret,
            "annualised_volatility": ann_vol,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "max_drawdown": max_dd,
            "calmar_ratio": calmar,
            "cvar_95": cvar_95,
            "hit_rate": float((returns > 0).mean()),
            "win_loss_ratio": self._win_loss_ratio(returns),
        }

        if benchmark_returns is not None:
            common = returns.index.intersection(benchmark_returns.index)
            r, b = returns[common], benchmark_returns[common]
            excess = r - b
            te = float(excess.std() * np.sqrt(252))
            ir = float(excess.mean() * 252 / te) if te > 1e-10 else 0.0
            slope, intercept, *_ = stats.linregress(b.values, r.values)
            result.update(
                {
                    "beta": float(slope),
                    "alpha": float(intercept * 252),
                    "information_ratio": ir,
                    "tracking_error": te,
                }
            )

        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _max_drawdown(self, returns: pd.Series) -> float:
        cum = (1 + returns).cumprod()
        dd = (cum - cum.cummax()) / cum.cummax()
        return float(dd.min())

    def _win_loss_ratio(self, returns: pd.Series) -> float:
        wins = returns[returns > 0]
        losses = returns[returns < 0]
        if len(losses) == 0 or abs(losses.mean()) < 1e-12:
            return float("inf")
        return float(wins.mean() / abs(losses.mean()))
