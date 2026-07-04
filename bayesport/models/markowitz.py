"""Classic mean-variance (Markowitz) portfolio optimisation."""
from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np
import pandas as pd


@dataclass
class PortfolioWeights:
    weights: pd.Series
    expected_return: float   # annualised
    volatility: float        # annualised
    sharpe_ratio: float

    @property
    def weights_series(self) -> pd.Series:
        return self.weights


@dataclass
class EfficientFrontier:
    returns: np.ndarray
    volatilities: np.ndarray
    weights: list[pd.Series]


class MarkowitzOptimiser:
    """
    Classic mean-variance optimisation via CVXPY.

    All inputs are annualised; internally we work in daily units to keep
    the covariance matrix well-conditioned, then annualise results.
    """

    def __init__(
        self,
        expected_returns: pd.Series,
        covariance: np.ndarray,
        risk_free_rate: float = 0.04,
    ) -> None:
        self.mu = expected_returns          # annualised
        self.Sigma = covariance             # annualised
        self.rf = risk_free_rate
        self.tickers = expected_returns.index.tolist()
        self.n = len(self.tickers)

    # ------------------------------------------------------------------
    # Main optimisation
    # ------------------------------------------------------------------

    def optimise(
        self,
        target_return: float | None = None,
        target_volatility: float | None = None,
        max_weight: float = 0.20,
        min_weight: float = 0.0,
        long_only: bool = True,
    ) -> PortfolioWeights:
        """
        Min-variance subject to optional return or volatility target.
        If neither target is given, finds the global minimum-variance portfolio.
        """
        w = cp.Variable(self.n)
        port_var = cp.quad_form(w, self.Sigma)

        constraints = [cp.sum(w) == 1, w >= min_weight, w <= max_weight]

        if target_return is not None:
            constraints.append(self.mu.values @ w >= target_return)
            objective = cp.Minimize(port_var)
        elif target_volatility is not None:
            constraints.append(port_var <= target_volatility ** 2)
            objective = cp.Maximize(self.mu.values @ w)
        else:
            objective = cp.Minimize(port_var)

        return self._solve_and_build(objective, constraints, w)

    def max_sharpe(
        self,
        max_weight: float = 0.20,
        min_weight: float = 0.0,
    ) -> PortfolioWeights:
        """
        Maximise Sharpe ratio via the Sharpe-ratio convex reformulation.

        Substitution y = w / (mu_excess^T w) converts the fractional
        problem into a convex QP: min y^T Sigma y s.t. mu_excess^T y = 1.
        The true weights are w = y / sum(y).

        When the unconstrained solution violates max_weight, we fall back to
        scanning the efficient frontier and selecting the highest-Sharpe point.
        """
        mu_excess = self.mu.values - self.rf

        # Guard: if all expected excess returns are non-positive, fall back
        if (mu_excess <= 0).all():
            return self.min_variance(max_weight=max_weight, min_weight=min_weight)

        y = cp.Variable(self.n)
        constraints = [mu_excess @ y == 1, y >= 0]
        objective = cp.Minimize(cp.quad_form(y, self.Sigma))
        prob = cp.Problem(objective, constraints)
        prob.solve(solver=cp.CLARABEL, warm_start=True)

        if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            y_val = np.clip(y.value, 0, None)
            total = y_val.sum()
            if total > 1e-10:
                weights = y_val / total
                if weights.max() <= max_weight + 1e-5:
                    return self._build_portfolio(weights)

        # Constrained case: scan frontier and pick highest-Sharpe feasible point
        ef = self.efficient_frontier(
            n_points=60, max_weight=max_weight, min_weight=min_weight
        )
        if len(ef.returns) == 0:
            return self.min_variance(max_weight=max_weight, min_weight=min_weight)
        sharpes = np.array([
            (r - self.rf) / v if v > 1e-10 else -np.inf
            for r, v in zip(ef.returns, ef.volatilities)
        ])
        best = int(np.argmax(sharpes))
        return self._build_portfolio(ef.weights[best].values)

    def min_variance(
        self,
        max_weight: float = 0.20,
        min_weight: float = 0.0,
    ) -> PortfolioWeights:
        return self.optimise(max_weight=max_weight, min_weight=min_weight)

    def efficient_frontier(
        self,
        n_points: int = 50,
        max_weight: float = 0.20,
        min_weight: float = 0.0,
    ) -> EfficientFrontier:
        """Sweep target returns and collect (return, vol, weights) tuples."""
        mu_min = float(self.mu.min())
        mu_max = float(self.mu.max())
        targets = np.linspace(mu_min * 1.02, mu_max * 0.98, n_points)

        ret_list, vol_list, wt_list = [], [], []
        for r in targets:
            try:
                pw = self.optimise(
                    target_return=r,
                    max_weight=max_weight,
                    min_weight=min_weight,
                )
                ret_list.append(pw.expected_return)
                vol_list.append(pw.volatility)
                wt_list.append(pw.weights)
            except RuntimeError:
                continue

        return EfficientFrontier(
            returns=np.array(ret_list),
            volatilities=np.array(vol_list),
            weights=wt_list,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _solve_and_build(
        self,
        objective: cp.Objective,
        constraints: list,
        w: cp.Variable,
    ) -> PortfolioWeights:
        prob = cp.Problem(objective, constraints)
        prob.solve(solver=cp.CLARABEL, warm_start=True)
        if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            raise RuntimeError(f"Optimisation failed with status: {prob.status}")
        return self._build_portfolio(w.value)

    def _build_portfolio(self, weights: np.ndarray) -> PortfolioWeights:
        w = np.clip(weights, 0, None)
        w /= w.sum()
        ann_ret = float(self.mu.values @ w)
        ann_vol = float(np.sqrt(w @ self.Sigma @ w))
        sharpe = (ann_ret - self.rf) / ann_vol if ann_vol > 1e-10 else 0.0
        return PortfolioWeights(
            weights=pd.Series(w, index=self.tickers),
            expected_return=ann_ret,
            volatility=ann_vol,
            sharpe_ratio=sharpe,
        )
