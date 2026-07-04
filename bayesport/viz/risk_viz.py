"""Risk decomposition and uncertainty visualisation."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.figure import Figure


def plot_risk_decomposition(
    decomposition,
    title: str = "Portfolio Risk Decomposition",
) -> Figure:
    """
    Two-panel figure: pie (systematic vs idiosyncratic) + bar (factor contributions).
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Pie chart
    ax = axes[0]
    sizes = [decomposition.systematic_variance, decomposition.idiosyncratic_variance]
    labels = ["Systematic", "Idiosyncratic"]
    ax.pie(
        sizes,
        labels=labels,
        colors=["#2196F3", "#FF9800"],
        autopct="%1.1f%%",
        startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    )
    ax.set_title("Systematic vs Idiosyncratic", fontsize=12)

    # Bar chart — factor contributions
    ax = axes[1]
    fc = decomposition.factor_contributions.sort_values(ascending=False)
    ax.bar(fc.index, fc.values * 100, color="#4CAF50", alpha=0.85, edgecolor="white")
    ax.set_ylabel("% of Total Risk")
    ax.set_title("Factor Risk Contributions")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    return fig


def plot_weight_uncertainty(
    alloc_dist,
    title: str = "Posterior Weight Distribution (Bayesian)",
) -> Figure:
    """
    Bar chart of mean weights with 5th–95th percentile error bars.
    This visualises how uncertain the optimal allocation is.
    """
    fig, ax = plt.subplots(figsize=(13, 6))
    tickers = alloc_dist.mean_weights.index.tolist()
    x = np.arange(len(tickers))
    mean_w = alloc_dist.mean_weights.values * 100

    ax.bar(x, mean_w, alpha=0.65, color="#1976D2", label="Posterior mean")

    if alloc_dist.weight_quantiles is not None:
        lo = alloc_dist.weight_quantiles.loc[5].values * 100
        hi = alloc_dist.weight_quantiles.loc[95].values * 100
        ax.errorbar(
            x,
            mean_w,
            yerr=[mean_w - lo, hi - mean_w],
            fmt="none",
            color="black",
            capsize=4,
            linewidth=1.2,
            label="5th–95th percentile",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(tickers, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Portfolio Weight (%)")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    return fig


def plot_robustness_sweep(
    kappa_range: np.ndarray,
    portfolios: list,
    title: str = "Robustness–Performance Tradeoff",
) -> Figure:
    """Show how Sharpe ratio and max concentration change with κ."""
    sharpes = [pw.sharpe_ratio for pw in portfolios]
    max_wts = [float(pw.weights.max()) * 100 for pw in portfolios]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(kappa_range[: len(sharpes)], sharpes, "b-o", markersize=5)
    axes[0].set_xlabel("Robustness parameter κ")
    axes[0].set_ylabel("Sharpe Ratio")
    axes[0].set_title("Sharpe Ratio vs Robustness")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(kappa_range[: len(max_wts)], max_wts, "r-o", markersize=5)
    axes[1].set_xlabel("Robustness parameter κ")
    axes[1].set_ylabel("Max Position Weight (%)")
    axes[1].set_title("Concentration vs Robustness")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    return fig
