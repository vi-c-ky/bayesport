"""
Full Bayesian portfolio model via MCMC (PyMC / NUTS).

Unlike Black-Litterman (point estimate of mu), this model maintains full
posterior uncertainty over both mu and Sigma, then propagates that
uncertainty into portfolio weights.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


@dataclass
class AllocationDistribution:
    """Distribution over optimal portfolio weights from posterior samples."""
    mean_weights: pd.Series
    weight_std: pd.Series
    weight_quantiles: pd.DataFrame  # index=[5,25,75,95], columns=tickers


def _nearest_psd(A: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Project a symmetric matrix to the nearest PSD matrix."""
    A = (A + A.T) / 2
    eigvals, eigvecs = np.linalg.eigh(A)
    return eigvecs @ np.diag(np.clip(eigvals, eps, None)) @ eigvecs.T


class BayesianPortfolioModel:
    """
    Full Bayesian inference for portfolio parameters.

    Prior:
        mu    ~ Normal(mu_0, sigma_prior²)        per asset
        Sigma ~ LKJCholeskyCov(eta=2, sd~HalfNormal(0.15/√252))

    Likelihood:
        r_t   ~ MvNormal(mu, Sigma)

    After MCMC, we draw (mu_i, Sigma_i) pairs from the posterior and
    optimise a portfolio for each draw.  The result is a distribution
    over optimal allocations — capturing true parameter uncertainty.
    """

    def __init__(
        self,
        returns: pd.DataFrame,
        prior_mean: pd.Series,  # annualised prior (e.g. from Black-Litterman)
    ) -> None:
        self.returns = returns
        self.prior_mean = prior_mean
        self.tickers = returns.columns.tolist()
        self.n = len(self.tickers)
        self.trace = None
        self._mu_samples: np.ndarray | None = None      # (S, n) daily
        self._Sigma_samples: np.ndarray | None = None   # (S, n, n) daily

    # ------------------------------------------------------------------
    # MCMC fit
    # ------------------------------------------------------------------

    def fit(
        self,
        n_samples: int = 2000,
        n_chains: int = 2,
        target_accept: float = 0.9,
    ) -> None:
        """Run NUTS via PyMC. Stores posterior samples of mu and Sigma."""
        import pymc as pm  # deferred — heavy import

        daily_returns = self.returns.values.astype(np.float64)
        mu_0 = (self.prior_mean / 252).values.astype(np.float64)
        sigma_prior = 0.02 / np.sqrt(252)

        with pm.Model():
            mu = pm.Normal("mu", mu=mu_0, sigma=sigma_prior, shape=self.n)

            sd_dist = pm.HalfNormal.dist(sigma=0.15 / np.sqrt(252), shape=self.n)
            chol, _, _ = pm.LKJCholeskyCov(
                "chol_cov",
                n=self.n,
                eta=2.0,
                sd_dist=sd_dist,
                compute_corr=True,
            )

            pm.MvNormal("obs", mu=mu, chol=chol, observed=daily_returns)

            self.trace = pm.sample(
                draws=n_samples,
                chains=n_chains,
                target_accept=target_accept,
                progressbar=True,
                return_inferencedata=True,
            )

        # Extract and flatten chain × draw dimensions
        mu_post = self.trace.posterior["mu"].values      # (chains, draws, n)
        chol_post = self.trace.posterior["chol_cov"].values  # (chains, draws, n, n)

        S = mu_post.shape[0] * mu_post.shape[1]
        self._mu_samples = mu_post.reshape(S, self.n)
        chol_flat = chol_post.reshape(S, self.n, self.n)
        self._Sigma_samples = np.einsum("sij,skj->sik", chol_flat, chol_flat)

    # ------------------------------------------------------------------
    # Posterior predictive allocation
    # ------------------------------------------------------------------

    def posterior_predictive_allocation(
        self,
        n_portfolios: int = 500,
        method: str = "max_sharpe",
    ) -> AllocationDistribution:
        """
        Draw n_portfolios posterior samples, optimise each, return weight dist.

        This directly quantifies how uncertain we should be about the
        optimal allocation — a feature impossible in classical MVO.
        """
        from .markowitz import MarkowitzOptimiser  # avoid circular at module load

        if self._mu_samples is None:
            raise RuntimeError("Call fit() before posterior_predictive_allocation().")

        total = len(self._mu_samples)
        idx = np.random.choice(total, size=min(n_portfolios, total), replace=False)

        all_weights: list[np.ndarray] = []
        for i in idx:
            mu_i = pd.Series(self._mu_samples[i] * 252, index=self.tickers)
            Sigma_i = _nearest_psd(self._Sigma_samples[i] * 252)
            try:
                opt = MarkowitzOptimiser(mu_i, Sigma_i)
                pw = opt.max_sharpe() if method == "max_sharpe" else opt.min_variance()
                all_weights.append(pw.weights.values)
            except Exception:
                continue

        if not all_weights:
            raise RuntimeError("All portfolio optimisations failed in posterior draw.")

        W = np.array(all_weights)  # (n_successful, n_assets)
        return AllocationDistribution(
            mean_weights=pd.Series(W.mean(axis=0), index=self.tickers),
            weight_std=pd.Series(W.std(axis=0), index=self.tickers),
            weight_quantiles=pd.DataFrame(
                np.percentile(W, [5, 25, 75, 95], axis=0),
                index=[5, 25, 75, 95],
                columns=self.tickers,
            ),
        )
