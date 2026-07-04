"""Tests for risk modules."""
import numpy as np
import pandas as pd
import pytest

from bayesport.risk.cvar import CVaROptimiser
from bayesport.risk.factor_model import FactorRiskDecomposer
from bayesport.risk.stress_test import StressTester, HISTORICAL_SCENARIOS


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def daily_returns():
    rng = np.random.default_rng(0)
    tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "META"]
    dates = pd.date_range("2018-01-02", periods=600, freq="B")
    data = rng.standard_normal((600, 5)) * 0.012 + 0.0003
    return pd.DataFrame(data, index=dates, columns=tickers)


@pytest.fixture
def equal_weights(daily_returns):
    n = len(daily_returns.columns)
    return pd.Series(np.ones(n) / n, index=daily_returns.columns)


# ── CVaR ──────────────────────────────────────────────────────────────────────

class TestCVaR:
    def test_cvar_geq_var(self, daily_returns, equal_weights):
        """CVaR ≥ VaR by definition (average of worst α% must be ≥ the threshold)."""
        opt = CVaROptimiser(daily_returns, alpha=0.05)
        port_ret = daily_returns @ equal_weights
        var_5 = -float(np.quantile(port_ret.values, 0.05))
        cvar_5 = opt.compute_cvar(equal_weights)
        assert cvar_5 >= var_5 - 1e-8, f"CVaR ({cvar_5:.6f}) < VaR ({var_5:.6f})"

    def test_min_cvar_weights_sum_to_one(self, daily_returns):
        opt = CVaROptimiser(daily_returns, alpha=0.05)
        pw = opt.optimise_min_cvar()
        assert abs(pw.weights.sum() - 1.0) < 1e-4

    def test_min_cvar_non_negative(self, daily_returns):
        opt = CVaROptimiser(daily_returns, alpha=0.05)
        pw = opt.optimise_min_cvar(min_weight=0.0)
        assert (pw.weights >= -1e-5).all()

    def test_cvar_frontier_returns_valid(self, daily_returns):
        opt = CVaROptimiser(daily_returns, alpha=0.05)
        frontier = opt.cvar_efficient_frontier(n_points=10)
        assert len(frontier.returns) > 3
        assert len(frontier.cvars) == len(frontier.returns)

    def test_target_return_constraint(self, daily_returns):
        opt = CVaROptimiser(daily_returns, alpha=0.05)
        # Equal-weight is always feasible; target 80% of its realised return.
        # Use max_weight=0.60 (not the default 0.20) so the solver has
        # a non-degenerate weight space to explore with 5 assets.
        ew = pd.Series(np.ones(5) / 5, index=daily_returns.columns)
        ew_ann = float((daily_returns @ ew).mean() * 252)
        target = max(ew_ann * 0.80, 0.005)
        pw = opt.optimise_min_cvar(target_return=target, max_weight=0.60)
        assert pw.expected_return >= target - 0.02


# ── Factor Risk ───────────────────────────────────────────────────────────────

class TestFactorRisk:
    def _make_decomposer(self, daily_returns):
        rng = np.random.default_rng(1)
        T = len(daily_returns)
        factor_data = rng.standard_normal((T, 3)) * 0.008
        factors = pd.DataFrame(
            factor_data, index=daily_returns.index, columns=["Mkt-RF", "SMB", "HML"]
        )
        betas = pd.DataFrame(
            rng.standard_normal((5, 3)) * 0.6 + 0.8,
            index=daily_returns.columns,
            columns=["Mkt-RF", "SMB", "HML"],
        )
        return FactorRiskDecomposer(daily_returns, factors, betas)

    def test_systematic_plus_idio_equals_total(self, daily_returns, equal_weights):
        decomposer = self._make_decomposer(daily_returns)
        result = decomposer.decompose(equal_weights)
        computed = result.systematic_variance + result.idiosyncratic_variance
        assert abs(computed - result.total_variance) < 1e-10, (
            f"Sys ({result.systematic_variance:.4e}) + "
            f"Idio ({result.idiosyncratic_variance:.4e}) = {computed:.4e} "
            f"≠ Total ({result.total_variance:.4e})"
        )

    def test_systematic_fraction_in_bounds(self, daily_returns, equal_weights):
        decomposer = self._make_decomposer(daily_returns)
        result = decomposer.decompose(equal_weights)
        assert 0.0 <= result.systematic_fraction <= 1.0

    def test_asset_contributions_sum_to_one(self, daily_returns, equal_weights):
        decomposer = self._make_decomposer(daily_returns)
        result = decomposer.decompose(equal_weights)
        assert abs(result.asset_contributions.sum() - 1.0) < 1e-8


# ── Stress Test ───────────────────────────────────────────────────────────────

class TestStressTest:
    def _make_tester_with_history(self, daily_returns):
        """Extend returns back to cover GFC 2008."""
        rng = np.random.default_rng(2)
        crisis_dates = pd.date_range("2008-09-01", "2009-03-31", freq="B")
        crisis_data = rng.standard_normal((len(crisis_dates), 5)) * 0.025 - 0.002
        crisis_ret = pd.DataFrame(
            crisis_data, index=crisis_dates, columns=daily_returns.columns
        )
        extended = pd.concat([crisis_ret, daily_returns]).sort_index()
        return StressTester(extended)

    def test_historical_result_has_negative_drawdown(self, daily_returns, equal_weights):
        tester = self._make_tester_with_history(daily_returns)
        result = tester.run_historical(equal_weights, "gfc_2008")
        assert result.max_drawdown <= 0, "Max drawdown must be non-positive"

    def test_cvar_positive(self, daily_returns, equal_weights):
        tester = self._make_tester_with_history(daily_returns)
        result = tester.run_historical(equal_weights, "gfc_2008")
        assert result.cvar_95 >= 0

    def test_var_leq_cvar(self, daily_returns, equal_weights):
        tester = self._make_tester_with_history(daily_returns)
        result = tester.run_historical(equal_weights, "gfc_2008")
        assert result.var_95 <= result.cvar_95 + 1e-8

    def test_unknown_scenario_raises(self, daily_returns, equal_weights):
        tester = StressTester(daily_returns)
        with pytest.raises(ValueError, match="Unknown scenario"):
            tester.run_historical(equal_weights, "nonexistent_scenario")

    def test_hypothetical_scenario_runs(self, daily_returns, equal_weights):
        tester = StressTester(daily_returns)
        result = tester.run_hypothetical(
            equal_weights, {"equity_shock": -0.30}, "equity_crash_30pct"
        )
        assert isinstance(result.portfolio_return, float)
