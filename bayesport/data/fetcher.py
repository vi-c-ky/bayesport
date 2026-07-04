"""Yahoo Finance price data fetcher with local disk cache."""
from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import pandas as pd
import yfinance as yf

DEFAULT_TICKERS: list[str] = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "BRK-B", "JPM",
    "JNJ", "UNH", "XOM", "CVX", "PG", "KO", "PEP", "WMT", "HD", "MCD",
    "BA", "CAT", "GE", "MMM", "NEE", "DUK", "PFE", "MRK", "ABBV",
    "VZ", "T", "INTC",
]

DEFAULT_START = "2010-01-01"
DEFAULT_END = "2024-12-31"


class PriceDataFetcher:
    """Fetch daily adjusted close prices from Yahoo Finance."""

    def __init__(self, cache_dir: str = "data/cache") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fetch(
        self,
        tickers: list[str],
        start_date: str = DEFAULT_START,
        end_date: str = DEFAULT_END,
    ) -> pd.DataFrame:
        """Return DataFrame (index=dates, columns=tickers) of adj-close prices."""
        cache_path = self._cache_path(tickers, start_date, end_date)
        if cache_path.exists():
            with open(cache_path, "rb") as fh:
                return pickle.load(fh)

        prices = self._download(tickers, start_date, end_date)

        with open(cache_path, "wb") as fh:
            pickle.dump(prices, fh)

        return prices

    def get_sp500_tickers(self) -> list[str]:
        """Fetch current S&P 500 constituents from Wikipedia."""
        tables = pd.read_html(
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        )
        return (
            tables[0]["Symbol"]
            .str.replace(".", "-", regex=False)
            .tolist()
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _download(
        self, tickers: list[str], start_date: str, end_date: str
    ) -> pd.DataFrame:
        raw = yf.download(
            tickers,
            start=start_date,
            end=end_date,
            auto_adjust=True,
            progress=False,
        )
        if isinstance(raw.columns, pd.MultiIndex):
            prices = raw["Close"]
        else:
            prices = raw[["Close"]].rename(columns={"Close": tickers[0]})

        prices = prices.dropna(how="all")
        prices.index = pd.to_datetime(prices.index)
        # Ensure column order matches requested tickers
        available = [t for t in tickers if t in prices.columns]
        return prices[available]

    def _cache_path(
        self, tickers: list[str], start_date: str, end_date: str
    ) -> Path:
        key = f"{'_'.join(sorted(tickers))}_{start_date}_{end_date}"
        h = hashlib.md5(key.encode()).hexdigest()[:12]
        return self.cache_dir / f"prices_{h}.pkl"
