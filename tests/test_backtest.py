"""Tests for backtesting engine and metrics."""
import numpy as np
import pandas as pd
import pytest

from bayesport.backtesting.engine import WalkForwardBacktester
from bayesport.backtesting.metrics import BacktestMetrics
from bayesport.backtesting.benchmark import BenchmarkComparator


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def long_returns():
    """1260 trading days (~5 years) for 5 assets."""
    rng = np.random.default_rng(7)
    tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "META"]
    dates = pd.date_range("2015-01-02", periods=1260, freq="B")
    data = rng.standard_normal((1260, 5)) * 0.012 + 0.0004
    return pd.DataFrame(data, index=dates, columns=tickers)


def equal_weight_factory(returns: pd.DataFrame) -> dict:
    n = len(returns.columns)
    return {"weights": pd.Series(np.ones(n) / n, index=returns.columns)}


def markowitz_factory(returns: pd.DataFrame) -> dict:
    from bayesport.data.preprocessor import ReturnPreprocessor
    from bayesport.models.markowitz import MarkowitzOptimiser
    prep = ReturnPreprocessor()
    mu = prep.estimate_expected_returns(returns, method="historical")
    Sigma = prep.estimate_covariance(returns, method="ledoit_wolf") * 252
    opt = MarkowitzOptimiser(mu, Sigma)
    pw = opt.min_variance()
    return {"weights": pw.weights}


# ── Engine ────────────────────────────────────────────────────────────────────

class TestWalkForwardBacktester:
    def test_returns_not_empty(self, long_returns):
        bt = WalkForwardBacktester(
            long_returns, equal_weight_factory,
            train_window_years=2.0, rebalance_frequency="quarterly"
        )
        result = bt.run()
        assert len(result.returns) > 0

    def test_returns_index_is_datetimeindex(self, long_returns):
        bt = WalkForwardBacktester(
            long_returns, equal_weight_factory, train_window_years=2.0
        )
        result = bt.run()
        assert isinstance(result.returns.index, pd.DatetimeIndex)

    def test_weights_sum_to_one_each_period(self, long_returns):
        bt = WalkForwardBacktester(
            long_returns, equal_weight_factory, train_window_years=2.0
        )
        result = bt.run()
        row_sums = result.weights.sum(axis=1)
        assert (row_sums - 1.0).abs().max() < 1e-4

    def test_transaction_costs_non_negative(self, long_returns):
        bt = WalkForwardBacktester(
            long_returns, equal_weight_factory,
            train_window_years=2.0, transaction_cost_bps=10.0
        )
        result = bt.run()
        assert result.transaction_costs >= 0

    def test_rebalance_dates_count(self, long_returns):
        bt = WalkForwardBacktester(
            long_returns, equal_weight_factory,
            train_window_years=2.0, rebalance_frequency="quarterly"
        )
        result = bt.run()
        # ~3 years of test period / 4 per year ≈ 12 rebalances
        assert len(result.rebalance_dates) >= 8

    def test_markowitz_factory_runs(self, long_returns):
        bt = WalkForwardBacktester(
            long_returns, markowitz_factory,
            train_window_years=2.0, rebalance_frequency="annually"
        )
        result = bt.run()
        assert len(result.returns) > 0


# ── Metrics ───────────────────────────────────────────────────────────────────

class TestBacktestMetrics:
    def _sample_returns(self):
        rng = np.random.default_rng(3)
        dates = pd.date_range("2020-01-02", periods=756, freq="B")
        return pd.Series(rng.standard_normal(756) * 0.01 + 0.0005, index=dates)

    def test_sharpe_in_range(self):
        returns = self._sample_returns()
        metrics = BacktestMetrics(risk_free_rate=0.04).compute_all(returns)
        assert -5 < metrics["sharpe_ratio"] < 10

    def test_max_drawdown_non_positive(self):
        returns = self._sample_returns()
        metrics = BacktestMetrics().compute_all(returns)
        assert metrics["max_drawdown"] <= 0

    def test_hit_rate_in_01(self):
        returns = self._sample_returns()
        metrics = BacktestMetrics().compute_all(returns)
        assert 0.0 <= metrics["hit_rate"] <= 1.0

    def test_cvar_non_negative(self):
        returns = self._sample_returns()
        metrics = BacktestMetrics().compute_all(returns)
        assert metrics["cvar_95"] >= 0

    def test_with_benchmark_includes_alpha_beta(self):
        rng = np.random.default_rng(4)
        dates = pd.date_range("2020-01-02", periods=504, freq="B")
        r = pd.Series(rng.standard_normal(504) * 0.01 + 0.0004, index=dates)
        b = pd.Series(rng.standard_normal(504) * 0.01 + 0.0003, index=dates)
        metrics = BacktestMetrics().compute_all(r, benchmark_returns=b)
        assert "beta" in metrics
        assert "alpha" in metrics
        assert "information_ratio" in metrics


# ── Benchmark ─────────────────────────────────────────────────────────────────

class TestBenchmarkComparator:
    def test_equal_weight_sums_correct(self, long_returns):
        cmp = BenchmarkComparator(long_returns)
        ew = cmp.equal_weight_returns()
        assert isinstance(ew, pd.Series)
        assert len(ew) == len(long_returns)

    def test_compare_returns_dataframe(self, long_returns):
        cmp = BenchmarkComparator(long_returns)
        strategy = long_returns.iloc[:, 0]  # just use AAPL as "strategy"
        df = cmp.compare(strategy, name="AAPL")
        assert "sharpe_ratio" in df.columns
        assert "AAPL" in df.index
        assert "equal_weight" in df.index
