"""Return computation and covariance estimation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf, OAS


class ReturnPreprocessor:
    """Compute returns and estimate covariance / expected returns from price data."""

    # ------------------------------------------------------------------
    # Returns
    # ------------------------------------------------------------------

    def compute_returns(
        self, prices: pd.DataFrame, method: str = "log"
    ) -> pd.DataFrame:
        """Compute log or simple returns from price DataFrame."""
        if method == "log":
            return np.log(prices / prices.shift(1)).dropna()
        if method == "simple":
            return prices.pct_change().dropna()
        raise ValueError(f"Unknown method '{method}'. Use 'log' or 'simple'.")

    # ------------------------------------------------------------------
    # Covariance
    # ------------------------------------------------------------------

    def estimate_covariance(
        self, returns: pd.DataFrame, method: str = "ledoit_wolf"
    ) -> np.ndarray:
        """
        Estimate covariance matrix from daily returns.

        Methods
        -------
        sample             : raw sample covariance (ill-conditioned for n>T/10)
        ledoit_wolf        : Oracle shrinkage toward scaled identity (sklearn)
        oas                : Oracle Approximating Shrinkage (better small-sample)
        constant_correlation: Elton-Gruber average-correlation target
        exponential_weighted: EWMA with 63-day half-life
        """
        X = returns.values

        if method == "sample":
            return np.cov(X.T)

        if method == "ledoit_wolf":
            return LedoitWolf().fit(X).covariance_

        if method == "oas":
            return OAS().fit(X).covariance_

        if method == "constant_correlation":
            return self._constant_correlation(X)

        if method == "exponential_weighted":
            return self._ewma_covariance(returns)

        raise ValueError(f"Unknown covariance method: '{method}'.")

    def _constant_correlation(self, X: np.ndarray) -> np.ndarray:
        """Elton-Gruber shrinkage toward constant-correlation target."""
        n, p = X.shape
        S = np.cov(X.T)
        std = np.sqrt(np.diag(S))
        corr = S / np.outer(std, std)
        np.fill_diagonal(corr, 1.0)

        rho_bar = (corr.sum() - p) / (p * (p - 1))
        target_corr = np.full_like(corr, rho_bar)
        np.fill_diagonal(target_corr, 1.0)
        target = np.outer(std, std) * target_corr

        alpha = LedoitWolf().fit(X).shrinkage_
        return (1 - alpha) * S + alpha * target

    def _ewma_covariance(self, returns: pd.DataFrame, halflife: int = 63) -> np.ndarray:
        """Exponentially weighted moving average covariance."""
        lam = 0.5 ** (1.0 / halflife)
        T = len(returns)
        w = lam ** np.arange(T - 1, -1, -1)
        w /= w.sum()
        X = returns.values
        mu = (w[:, None] * X).sum(axis=0)
        X_c = X - mu
        return (w[:, None] * X_c).T @ X_c

    # ------------------------------------------------------------------
    # Expected returns
    # ------------------------------------------------------------------

    def estimate_expected_returns(
        self,
        returns: pd.DataFrame,
        method: str = "historical",
        **kwargs,
    ) -> pd.Series:
        """
        Estimate annualised expected returns.

        Methods
        -------
        historical : sample mean × 252  (very noisy — baseline only)
        capm       : beta × market_premium  (requires market_returns kwarg)
        shrinkage  : James-Stein shrinkage toward grand mean
        """
        if method == "historical":
            return returns.mean() * 252

        if method == "capm":
            mkt = kwargs.get("market_returns")
            rf = kwargs.get("risk_free_rate", 0.04 / 252)
            if mkt is None:
                raise ValueError("Pass market_returns=<pd.Series> for CAPM.")
            excess_mkt = mkt - rf
            betas = {}
            for col in returns.columns:
                excess = returns[col] - rf
                cov = np.cov(excess, excess_mkt)
                betas[col] = cov[0, 1] / cov[1, 1]
            mkt_premium = excess_mkt.mean() * 252
            return pd.Series({t: b * mkt_premium for t, b in betas.items()})

        if method == "shrinkage":
            mu_hat = returns.mean() * 252
            n, p = returns.shape
            grand_mean = mu_hat.mean()
            sigma2 = (returns.std() * np.sqrt(252)).mean() ** 2
            c = (p - 2) * sigma2 / (n * ((mu_hat - grand_mean) ** 2).sum() + 1e-12)
            c = float(np.clip(c, 0.0, 1.0))
            return (1 - c) * mu_hat + c * grand_mean

        raise ValueError(f"Unknown expected-return method: '{method}'.")
