"""
Conditional Value-at-Risk (Expected Shortfall) portfolio optimisation.

Uses the Rockafellar-Uryasev (2000) LP reformulation which allows CVaR
minimisation to be solved efficiently without scenario enumeration:

    CVaR_α(w) = min_{ν} { ν + (1/αT) Σ_t max(-r_t'w - ν, 0) }

This is a convex (linear) programme in (w, ν, z) where z_t = max(loss_t - ν, 0).
CVaR is a coherent risk measure — unlike VaR it satisfies subadditivity,
making it suitable for portfolio-level risk budgeting.
"""
from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np
import pandas as pd


@dataclass
class CVaRPortfolioWeights:
    weights: pd.Series
    expected_return: float
    volatility: float
    sharpe_ratio: float
    cvar: float = 0.0

    @property
    def weights_series(self) -> pd.Series:
        return self.weights


@dataclass
class CVaREfficientFrontier:
    returns: np.ndarray
    cvars: np.ndarray
    weights: list[pd.Series]


class CVaROptimiser:
    """
    Minimise CVaR (Expected Shortfall) using the R-U LP formulation.

    Parameters
    ----------
    returns : pd.DataFrame  daily scenario returns (T × n_assets)
    alpha   : float         tail probability (0.05 = worst 5% of days)
    """

    def __init__(self, returns: pd.DataFrame, alpha: float = 0.05) -> None:
        self.returns = returns
        self.alpha = alpha
        self.tickers = returns.columns.tolist()
        self.n = len(self.tickers)
        self.T = len(returns)
        self.scenarios = returns.values  # (T, n)
        self.rf = 0.04

    # ------------------------------------------------------------------
    # Point estimate
    # ------------------------------------------------------------------

    def compute_cvar(self, weights: pd.Series) -> float:
        """Historical CVaR for a given weight vector (positive = loss)."""
        port_ret = self.scenarios @ weights.reindex(self.tickers).values
        cutoff = np.quantile(port_ret, self.alpha)
        tail = port_ret[port_ret <= cutoff]
        return float(-tail.mean()) if len(tail) > 0 else 0.0

    # ------------------------------------------------------------------
    # Optimisation
    # ------------------------------------------------------------------

    def optimise_min_cvar(
        self,
        target_return: float | None = None,
        max_cvar: float | None = None,
        max_weight: float = 0.20,
        min_weight: float = 0.0,
    ) -> CVaRPortfolioWeights:
        """
        Minimise CVaR via Rockafellar-Uryasev LP.

        Variables: w (weights), ν (VaR threshold), z_t (tail exceedance)
        """
        w = cp.Variable(self.n)
        z = cp.Variable(self.T)   # z_t ≥ max(loss_t - ν, 0)
        nu = cp.Variable()        # VaR threshold

        losses = -self.scenarios @ w  # (T,) positive when portfolio loses

        cvar_expr = nu + (1.0 / (self.alpha * self.T)) * cp.sum(z)

        constraints = [
            z >= losses - nu,
            z >= 0,
            cp.sum(w) == 1,
            w >= min_weight,
            w <= max_weight,
        ]

        if target_return is not None:
            daily_target = target_return / 252
            constraints.append(
                (1.0 / self.T) * cp.sum(self.scenarios @ w) >= daily_target
            )

        if max_cvar is not None:
            objective = cp.Maximize((1.0 / self.T) * cp.sum(self.scenarios @ w))
            constraints.append(cvar_expr <= max_cvar)
        else:
            objective = cp.Minimize(cvar_expr)

        prob = cp.Problem(objective, constraints)
        prob.solve(solver=cp.CLARABEL, warm_start=True)
        if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            raise RuntimeError(f"CVaR optimisation failed: {prob.status}")

        weights_val = np.clip(w.value, 0, None)
        weights_val /= weights_val.sum()
        w_series = pd.Series(weights_val, index=self.tickers)

        ann_ret = float(self.returns.values.mean(axis=0) @ weights_val) * 252
        ann_vol = float(np.sqrt(252 * weights_val @ np.cov(self.scenarios.T) @ weights_val))
        sharpe = (ann_ret - self.rf) / ann_vol if ann_vol > 1e-10 else 0.0

        return CVaRPortfolioWeights(
            weights=w_series,
            expected_return=ann_ret,
            volatility=ann_vol,
            sharpe_ratio=sharpe,
            cvar=float(cvar_expr.value),
        )

    # ------------------------------------------------------------------
    # Frontier
    # ------------------------------------------------------------------

    def cvar_efficient_frontier(self, n_points: int = 50) -> CVaREfficientFrontier:
        """CVaR-return frontier (analogous to variance-return frontier)."""
        mu_min = float(self.scenarios.mean(axis=0).min() * 252)
        mu_max = float(self.scenarios.mean(axis=0).max() * 252)
        targets = np.linspace(mu_min * 1.02, mu_max * 0.98, n_points)

        ret_list, cvar_list, wt_list = [], [], []
        for r in targets:
            try:
                pw = self.optimise_min_cvar(target_return=r)
                ret_list.append(pw.expected_return)
                cvar_list.append(pw.cvar)
                wt_list.append(pw.weights)
            except RuntimeError:
                continue

        return CVaREfficientFrontier(
            returns=np.array(ret_list),
            cvars=np.array(cvar_list),
            weights=wt_list,
        )
