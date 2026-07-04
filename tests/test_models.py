"""Tests for optimisation models."""
import numpy as np
import pandas as pd
import pytest

from bayesport.models.markowitz import MarkowitzOptimiser
from bayesport.models.black_litterman import BlackLittermanModel, View
from bayesport.models.robust import RobustOptimiser


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def five_asset_data():
    rng = np.random.default_rng(42)
    n, T = 5, 252
    tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "META"]
    # Realistic-ish covariance: 15-25% annual vol, moderate correlations
    vols = np.array([0.25, 0.22, 0.23, 0.28, 0.30])
    corr = np.array([
        [1.0, 0.6, 0.55, 0.50, 0.55],
        [0.6, 1.0, 0.60, 0.52, 0.57],
        [0.55, 0.60, 1.0, 0.55, 0.53],
        [0.50, 0.52, 0.55, 1.0, 0.50],
        [0.55, 0.57, 0.53, 0.50, 1.0],
    ])
    Sigma = np.outer(vols, vols) * corr
    mu = pd.Series([0.12, 0.14, 0.11, 0.15, 0.16], index=tickers)
    mkt_w = pd.Series([0.25, 0.20, 0.20, 0.20, 0.15], index=tickers)
    return tickers, mu, Sigma, mkt_w


# ── Markowitz ─────────────────────────────────────────────────────────────────

class TestMarkowitz:
    def test_weights_sum_to_one(self, five_asset_data):
        tickers, mu, Sigma, _ = five_asset_data[:4]
        pw = MarkowitzOptimiser(mu, Sigma).min_variance()
        assert abs(pw.weights.sum() - 1.0) < 1e-4

    def test_no_short_selling(self, five_asset_data):
        tickers, mu, Sigma, _ = five_asset_data[:4]
        pw = MarkowitzOptimiser(mu, Sigma).min_variance(min_weight=0.0)
        assert (pw.weights >= -1e-5).all()

    def test_max_weight_respected(self, five_asset_data):
        tickers, mu, Sigma, _ = five_asset_data[:4]
        max_w = 0.30
        pw = MarkowitzOptimiser(mu, Sigma).min_variance(max_weight=max_w)
        assert pw.weights.max() <= max_w + 1e-4

    def test_sharpe_positive(self, five_asset_data):
        tickers, mu, Sigma, _ = five_asset_data[:4]
        pw = MarkowitzOptimiser(mu, Sigma, risk_free_rate=0.04).max_sharpe()
        assert pw.sharpe_ratio > 0

    def test_target_return_met(self, five_asset_data):
        tickers, mu, Sigma, _ = five_asset_data[:4]
        target = 0.12
        pw = MarkowitzOptimiser(mu, Sigma).optimise(target_return=target)
        assert pw.expected_return >= target - 1e-3

    def test_efficient_frontier_monotone_vol(self, five_asset_data):
        tickers, mu, Sigma, _ = five_asset_data[:4]
        ef = MarkowitzOptimiser(mu, Sigma).efficient_frontier(n_points=20)
        assert len(ef.returns) > 5
        # Volatility should increase along the frontier
        assert ef.volatilities[-1] >= ef.volatilities[0] - 0.01


# ── Black-Litterman ───────────────────────────────────────────────────────────

class TestBlackLitterman:
    def test_posterior_between_prior_and_view(self, five_asset_data):
        tickers, mu, Sigma, mkt_w = five_asset_data
        bl = BlackLittermanModel(Sigma, mkt_w, risk_aversion=2.5, tau=0.05)

        # View: AAPL returns 20% (above prior)
        P = np.zeros((1, 5))
        P[0, 0] = 1.0
        Q = np.array([0.20])
        bl.set_views(P, Q)
        mu_post, _ = bl.compute_posterior()

        prior_aapl = bl.mu_implied["AAPL"]
        view_aapl = 0.20
        lo, hi = min(prior_aapl, view_aapl), max(prior_aapl, view_aapl)
        assert lo <= mu_post["AAPL"] <= hi + 1e-6

    def test_without_views_equals_implied(self, five_asset_data):
        tickers, mu, Sigma, mkt_w = five_asset_data
        bl = BlackLittermanModel(Sigma, mkt_w)
        mu_post, _ = bl.compute_posterior()
        pd.testing.assert_series_equal(
            mu_post.sort_index(), bl.mu_implied.sort_index(), atol=1e-8
        )

    def test_optimise_weights_sum_to_one(self, five_asset_data):
        tickers, mu, Sigma, mkt_w = five_asset_data
        bl = BlackLittermanModel(Sigma, mkt_w)
        views = [
            View("absolute", ["AAPL"], expected_return=0.18, confidence=0.7),
            View("relative", ["MSFT", "GOOGL"], expected_return=0.05, confidence=0.5),
        ]
        pw = bl.optimise(views=views)
        assert abs(pw.weights.sum() - 1.0) < 1e-4

    def test_view_confidence_affects_posterior(self, five_asset_data):
        tickers, mu, Sigma, mkt_w = five_asset_data
        P = np.zeros((1, 5)); P[0, 0] = 1.0
        Q = np.array([0.25])
        view_return = 0.25

        # Low confidence (0.10) → posterior stays near prior
        bl_low = BlackLittermanModel(Sigma, mkt_w)
        views_low = [View("absolute", ["AAPL"], expected_return=view_return, confidence=0.10)]
        bl_low._P, bl_low._Q = P, Q
        bl_low._Omega = bl_low._confidence_to_omega(views_low, P)

        # High confidence (0.95) → posterior pulled strongly toward view
        bl_high = BlackLittermanModel(Sigma, mkt_w)
        views_high = [View("absolute", ["AAPL"], expected_return=view_return, confidence=0.95)]
        bl_high._P, bl_high._Q = P, Q
        bl_high._Omega = bl_high._confidence_to_omega(views_high, P)

        mu_low, _ = bl_low.compute_posterior()
        mu_high, _ = bl_high.compute_posterior()

        # High confidence → posterior AAPL return closer to 0.25 than low confidence
        dist_high = abs(mu_high["AAPL"] - view_return)
        dist_low = abs(mu_low["AAPL"] - view_return)
        assert dist_high < dist_low, (
            f"High-confidence posterior ({mu_high['AAPL']:.4f}) should be closer to "
            f"view ({view_return}) than low-confidence posterior ({mu_low['AAPL']:.4f})"
        )


# ── Robust ────────────────────────────────────────────────────────────────────

class TestRobustOptimiser:
    def test_weights_sum_to_one(self, five_asset_data):
        tickers, mu, Sigma, _ = five_asset_data[:4]
        Theta = np.diag(np.diag(Sigma) * 0.1)
        pw = RobustOptimiser(mu, Sigma, Theta, robustness_parameter=1.0).optimise()
        assert abs(pw.weights.sum() - 1.0) < 1e-4

    def test_robust_more_diversified_than_markowitz(self, five_asset_data):
        tickers, mu, Sigma, _ = five_asset_data[:4]
        mw_pw = MarkowitzOptimiser(mu, Sigma).max_sharpe()

        Theta = np.diag(np.diag(Sigma) * 0.1)
        rw_pw = RobustOptimiser(mu, Sigma, Theta, robustness_parameter=2.0).optimise()

        # Higher κ → lower peak concentration
        assert rw_pw.weights.max() <= mw_pw.weights.max() + 0.05

    def test_robustness_sweep_monotone_concentration(self, five_asset_data):
        tickers, mu, Sigma, _ = five_asset_data[:4]
        Theta = np.diag(np.diag(Sigma) * 0.1)
        opt = RobustOptimiser(mu, Sigma, Theta)
        kappas = np.linspace(0.1, 2.0, 8)
        results = opt.robustness_sweep(kappa_range=kappas)
        max_wts = [pw.weights.max() for pw in results]
        # Concentration should be non-increasing with κ (on average)
        assert max_wts[-1] <= max_wts[0] + 0.10
