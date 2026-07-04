"""
Black-Litterman model.

Bayesian update of implied equilibrium returns with analyst views:
    Prior  : mu_implied = delta * Sigma * w_market  (from CAPM equilibrium)
    Views  : P * mu = Q + eps,  eps ~ N(0, Omega)
    Posterior: standard Bayesian Gaussian-Gaussian conjugate update
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .markowitz import MarkowitzOptimiser, PortfolioWeights


@dataclass
class View:
    """A single investor view on expected returns."""
    view_type: str         # 'absolute' or 'relative'
    assets: list[str]      # one asset (absolute) or [long, short] (relative)
    expected_return: float  # annualised expected return of view portfolio
    confidence: float = 0.5  # 0 (no confidence) → 1 (certain)


class BlackLittermanModel:
    """
    Black-Litterman model with optional analyst views.

    Without views, returns the market-implied (equilibrium) portfolio.
    With views, blends the prior and view signals proportionally to confidence.
    """

    def __init__(
        self,
        covariance: np.ndarray,      # annualised
        market_weights: pd.Series,
        risk_aversion: float = 2.5,
        tau: float = 0.05,
    ) -> None:
        self.Sigma = covariance
        self.w_mkt = market_weights
        self.delta = risk_aversion
        self.tau = tau
        self.tickers = market_weights.index.tolist()
        self.n = len(self.tickers)

        # Implied equilibrium (annualised)
        self.mu_implied = pd.Series(
            self.delta * self.Sigma @ self.w_mkt.values,
            index=self.tickers,
        )

        self._P: np.ndarray | None = None
        self._Q: np.ndarray | None = None
        self._Omega: np.ndarray | None = None

    # ------------------------------------------------------------------
    # View specification
    # ------------------------------------------------------------------

    def set_views(
        self,
        P: np.ndarray,
        Q: np.ndarray,
        Omega: np.ndarray | None = None,
    ) -> None:
        """
        P  : (n_views, n_assets) pick matrix
        Q  : (n_views,) expected returns of view portfolios (annualised)
        Omega: (n_views, n_views) view uncertainty; auto-computed if None
        """
        self._P = P
        self._Q = Q
        if Omega is None:
            # Standard proportional approach: Omega ∝ P (tau Σ) P^T
            self._Omega = np.diag(np.diag(P @ (self.tau * self.Sigma) @ P.T))
        else:
            self._Omega = Omega

    # ------------------------------------------------------------------
    # Posterior
    # ------------------------------------------------------------------

    def compute_posterior(self) -> tuple[pd.Series, np.ndarray]:
        """
        Bayesian update of expected returns.

        Returns
        -------
        mu_BL : pd.Series  — posterior expected returns (annualised)
        Sigma_BL : np.ndarray — posterior covariance (annualised)
        """
        if self._P is None:
            return self.mu_implied.copy(), self.Sigma.copy()

        tauS = self.tau * self.Sigma
        tauS_inv = np.linalg.inv(tauS)
        Omega_inv = np.linalg.inv(self._Omega)

        # Posterior precision = prior precision + view precision
        post_prec = tauS_inv + self._P.T @ Omega_inv @ self._P
        post_cov = np.linalg.inv(post_prec)

        mu_post = post_cov @ (
            tauS_inv @ self.mu_implied.values + self._P.T @ Omega_inv @ self._Q
        )

        # Full posterior covariance includes estimation uncertainty
        Sigma_BL = self.Sigma + post_cov
        return pd.Series(mu_post, index=self.tickers), Sigma_BL

    # ------------------------------------------------------------------
    # Optimise
    # ------------------------------------------------------------------

    def optimise(
        self,
        views: list[View] | None = None,
        max_weight: float = 0.20,
        min_weight: float = 0.0,
    ) -> PortfolioWeights:
        """Build posterior from optional views and run Markowitz max-Sharpe."""
        if views is not None:
            P, Q = self._views_to_matrices(views)
            Omega = self._confidence_to_omega(views, P)
            self.set_views(P, Q, Omega)

        mu_post, Sigma_post = self.compute_posterior()
        opt = MarkowitzOptimiser(mu_post, Sigma_post, risk_free_rate=0.04)
        return opt.max_sharpe(max_weight=max_weight, min_weight=min_weight)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _views_to_matrices(self, views: list[View]) -> tuple[np.ndarray, np.ndarray]:
        idx = {t: i for i, t in enumerate(self.tickers)}
        rows, vals = [], []
        for v in views:
            row = np.zeros(self.n)
            if v.view_type == "absolute":
                row[idx[v.assets[0]]] = 1.0
            elif v.view_type == "relative":
                row[idx[v.assets[0]]] = 1.0
                row[idx[v.assets[1]]] = -1.0
            rows.append(row)
            vals.append(v.expected_return)
        return np.array(rows), np.array(vals)

    def _confidence_to_omega(
        self, views: list[View], P: np.ndarray
    ) -> np.ndarray:
        """
        Convert per-view confidence ∈ (0,1] to diagonal Omega.

        confidence=1 → Omega→0 (view is certain, posterior collapses to view)
        confidence=0.5 → Omega = proportional base (moderate uncertainty)
        confidence→0 → Omega→∞ (view is ignored, posterior stays at prior)

        Formula: Omega_i = base_i * (1/confidence - 1)
        """
        base = np.diag(P @ (self.tau * self.Sigma) @ P.T)
        scales = np.array([
            (1.0 / max(v.confidence, 1e-4)) - 1.0 for v in views
        ])
        return np.diag(base * np.clip(scales, 1e-8, None))
