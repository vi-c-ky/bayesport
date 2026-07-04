"""Fama-French factor data loader from Ken French's data library."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests


_FF_BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"


class FamaFrenchLoader:
    """Download and parse Fama-French factor returns (daily frequency)."""

    def __init__(self, cache_dir: str = "data/cache") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fetch_3_factors(self, start_date: str, end_date: str) -> pd.DataFrame:
        """Return daily FF-3 factors: Mkt-RF, SMB, HML, RF."""
        df = self._load("F-F_Research_Data_Factors_daily")
        df.columns = ["Date", "Mkt-RF", "SMB", "HML", "RF"]
        return self._clean(df, start_date, end_date)

    def fetch_5_factors(self, start_date: str, end_date: str) -> pd.DataFrame:
        """Return daily FF-5 factors: Mkt-RF, SMB, HML, RMW, CMA, RF."""
        df = self._load("F-F_Research_Data_5_Factors_2x3_daily")
        df.columns = ["Date", "Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
        return self._clean(df, start_date, end_date)

    def estimate_factor_loadings(
        self,
        returns: pd.DataFrame,
        factors: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        OLS regression of each asset's excess return on factor returns.

        Returns
        -------
        pd.DataFrame  shape (n_assets, n_factors)  — beta matrix
        """
        factor_cols = [c for c in factors.columns if c != "RF"]
        rf = factors["RF"] if "RF" in factors.columns else pd.Series(0.0, index=factors.index)

        common = returns.index.intersection(factors.index)
        ret = returns.loc[common]
        fac = factors.loc[common, factor_cols]

        betas: dict[str, dict] = {}
        X = np.column_stack([np.ones(len(fac)), fac.values])
        for ticker in ret.columns:
            excess = (ret[ticker] - rf.loc[common]).values
            coeffs, *_ = np.linalg.lstsq(X, excess, rcond=None)
            betas[ticker] = dict(zip(["alpha"] + factor_cols, coeffs))

        return pd.DataFrame(betas).T[factor_cols]

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _load(self, name: str) -> pd.DataFrame:
        """Download zip from Ken French's site, parse daily CSV, cache locally."""
        cache = self.cache_dir / f"{name}.parquet"
        if cache.exists():
            return pd.read_parquet(str(cache))

        url = _FF_BASE + name + ".zip"
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()

        with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
            csv_name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
            raw_text = z.open(csv_name).read().decode("utf-8", errors="replace")

        # Find first line that starts with a digit (the actual data)
        lines = raw_text.splitlines()
        data_lines = []
        in_data = False
        for line in lines:
            stripped = line.strip()
            if not in_data:
                if stripped and stripped[0].isdigit():
                    in_data = True
            if in_data:
                if not stripped or not stripped[0].isdigit():
                    break
                data_lines.append(stripped)

        df = pd.read_csv(io.StringIO("\n".join(data_lines)), header=None)
        df.to_parquet(str(cache))
        return df

    def _clean(self, df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
        date_col = df.columns[0]
        df[date_col] = pd.to_datetime(df[date_col].astype(str), format="%Y%m%d")
        df = df.set_index(date_col)
        df = df.astype(float) / 100.0  # percent → decimal
        return df.loc[start:end]
