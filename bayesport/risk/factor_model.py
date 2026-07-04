"""
Factor risk decomposition.

Total portfolio variance = Systematic + Idiosyncratic:

    σ²_p = w'BFB'w  +  w'Dw

where:
    B = (n_assets × n_factors) factor loading (beta) matrix
    F = (n_factors × n_factors) factor covariance matrix
    D = diagonal matrix of per-asset residual (idiosyncratic) variances
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class RiskDecomposition:
    total_variance: float
    systematic_variance: float
    idiosyncratic_variance: float
    systematic_fraction: float
    factor_contributions: pd.Series   # fraction of total risk per factor
    asset_contributions: pd.Series    # fraction of total risk per asset


class FactorRiskDecomposer:
    """
    Decompose portfolio risk into systematic (factor) and idiosyncratic parts.

    Parameters
    ----------
    returns        : (T × n_assets) daily returns DataFrame
    factor_returns : (T × n_factors) factor returns (e.g. FF-3)
    betas          : (n_assets × n_factors) factor loading matrix
    """

    def __init__(
        self,
        returns: pd.DataFrame,
        factor_returns: pd.DataFrame,
        betas: pd.DataFrame,
    ) -> None:
        self.returns = returns
        self.factor_returns = factor_returns
        self.betas = betas
        self.tickers = returns.columns.tolist()
        self.factors = betas.columns.tolist()

        common = returns.index.intersection(factor_returns.index)
        fac = factor_returns.loc[common, self.factors]
        ret = returns.loc[common]

        self.F = np.cov(fac.values.T)  # (k, k)

        B = betas.loc[self.tickers].values  # (n, k)
        fitted = fac.values @ B.T           # (T, n)
        residuals = ret.values - fitted
        self.D = np.diag(np.var(residuals, axis=0))  # (n, n) diagonal

    # ------------------------------------------------------------------
    # Decompose
    # ------------------------------------------------------------------

    def decompose(self, weights: pd.Series) -> RiskDecomposition:
        """
        Decompose portfolio variance for the given weight vector.

        Marginal risk contribution of asset i:
            MRC_i = w_i * (∂σ²_p / ∂w_i) / σ²_p
        """
        w = weights.reindex(self.tickers).values
        B = self.betas.loc[self.tickers].values  # (n, k)

        BFBt = B @ self.F @ B.T           # (n, n) systematic covariance
        sys_var = float(w @ BFBt @ w)
        idio_var = float(w @ self.D @ w)
        total_var = sys_var + idio_var

        # Per-factor contribution (assuming orthogonal F for simplicity)
        factor_exposure = B.T @ w  # (k,)
        factor_contrib_raw = factor_exposure ** 2 * np.diag(self.F)
        factor_contrib = pd.Series(
            factor_contrib_raw / (total_var + 1e-12),
            index=self.factors,
        )

        # Per-asset marginal contribution
        total_cov = BFBt + self.D
        mrc = w * (total_cov @ w) / (total_var + 1e-12)
        asset_contrib = pd.Series(mrc, index=self.tickers)

        return RiskDecomposition(
            total_variance=total_var,
            systematic_variance=sys_var,
            idiosyncratic_variance=idio_var,
            systematic_fraction=sys_var / (total_var + 1e-12),
            factor_contributions=factor_contrib,
            asset_contributions=asset_contrib,
        )
