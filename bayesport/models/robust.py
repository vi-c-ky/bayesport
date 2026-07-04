"""
Robust mean-variance optimisation with ellipsoidal uncertainty set.

Theory
------
Standard MVO maximises w'μ - λ w'Σw.  When μ is uncertain, we instead
maximise the worst-case return over an ellipsoidal uncertainty set:

    U = { μ : (μ - μ̂)' Θ⁻¹ (μ - μ̂) ≤ κ² }

This yields the tractable convex problem:

    max_w  w'μ̂ - κ ‖Θ^{1/2} w‖₂ - λ w'Σw

Higher κ (robustness parameter) → portfolio hedges against estimation error
→ lower concentration, lower expected return, more diversification.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import cvxpy as cp

from .markowitz import PortfolioWeights


class RobustOptimiser:
    """
    Robust mean-variance optimisation.

    Parameters
    ----------
    expected_returns : annualised expected returns
    covariance       : annualised covariance matrix
    return_uncertainty : Θ — uncertainty in expected returns (same scale as Σ)
    robustness_parameter : κ — controls the size of the uncertainty set
    """

    def __init__(
        self,
        expected_returns: pd.Series,
        covariance: np.ndarray,
        return_uncertainty: np.ndarray,
        robustness_parameter: float = 1.0,
        risk_free_rate: float = 0.04,
    ) -> None:
        self.mu = expected_returns
        self.Sigma = covariance
        self.Theta = return_uncertainty
        self.kappa = robustness_parameter
        self.rf = risk_free_rate
        self.tickers = expected_returns.index.tolist()
        self.n = len(self.tickers)

        # Precompute Cholesky of Theta for robust penalty
        self._Theta_chol = np.linalg.cholesky(
            self.Theta + 1e-8 * np.eye(self.n)
        )

    # ------------------------------------------------------------------
    # Optimisation
    # ------------------------------------------------------------------

    def optimise(
        self,
        max_weight: float = 0.20,
        min_weight: float = 0.0,
        risk_aversion: float = 1.0,
    ) -> PortfolioWeights:
        """
        Solve: max  w'μ - κ ‖Θ^{1/2} w‖₂ - λ w'Σw
               s.t. sum(w)=1, min_weight ≤ w ≤ max_weight
        """
        w = cp.Variable(self.n)

        robust_penalty = self.kappa * cp.norm(self._Theta_chol.T @ w, 2)
        variance_penalty = risk_aversion * cp.quad_form(w, self.Sigma)

        objective = cp.Maximize(
            self.mu.values @ w - robust_penalty - variance_penalty
        )
        constraints = [cp.sum(w) == 1, w >= min_weight, w <= max_weight]

        prob = cp.Problem(objective, constraints)
        prob.solve(solver=cp.CLARABEL, warm_start=True)
        if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            raise RuntimeError(f"Robust optimisation failed: {prob.status}")

        weights = np.clip(w.value, 0, None)
        weights /= weights.sum()
        w_series = pd.Series(weights, index=self.tickers)
        ann_ret = float(self.mu.values @ weights)
        ann_vol = float(np.sqrt(weights @ self.Sigma @ weights))
        sharpe = (ann_ret - self.rf) / ann_vol if ann_vol > 1e-10 else 0.0

        return PortfolioWeights(
            weights=w_series,
            expected_return=ann_ret,
            volatility=ann_vol,
            sharpe_ratio=sharpe,
        )

    def robustness_sweep(
        self,
        kappa_range: np.ndarray | None = None,
        **optimise_kwargs,
    ) -> list[PortfolioWeights]:
        """
        Solve for a range of κ values.

        Higher κ → more conservative (lower concentration, lower return).
        Use this to visualise the robustness–performance tradeoff.
        """
        if kappa_range is None:
            kappa_range = np.linspace(0, 3, 20)

        results = []
        orig = self.kappa
        for kappa in kappa_range:
            self.kappa = kappa
            try:
                results.append(self.optimise(**optimise_kwargs))
            except RuntimeError:
                pass
        self.kappa = orig
        return results
