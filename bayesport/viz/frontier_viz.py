"""Efficient frontier visualisation."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure


def plot_efficient_frontier(
    frontier_data,
    title: str = "Efficient Frontier",
    mark_portfolios: dict | None = None,
    risk_free_rate: float = 0.04,
) -> Figure:
    """
    Scatter plot of (volatility, return) pairs colour-coded by Sharpe ratio.

    Parameters
    ----------
    frontier_data    : EfficientFrontierData with .returns, .volatilities, .sharpe_ratios
    mark_portfolios  : optional {label: PortfolioWeights} to highlight special points
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    sc = ax.scatter(
        frontier_data.volatilities * 100,
        frontier_data.returns * 100,
        c=frontier_data.sharpe_ratios,
        cmap="viridis",
        s=30,
        alpha=0.85,
        zorder=3,
    )
    plt.colorbar(sc, ax=ax, label="Sharpe Ratio")

    if mark_portfolios:
        marker_styles = ["*", "D", "^", "s", "P"]
        colors = ["red", "blue", "darkorange", "purple", "green"]
        for (label, pw), marker, color in zip(
            mark_portfolios.items(), marker_styles, colors
        ):
            ax.scatter(
                pw.volatility * 100,
                pw.expected_return * 100,
                marker=marker,
                s=300,
                color=color,
                label=label,
                zorder=5,
                edgecolors="black",
                linewidths=0.5,
            )
        ax.legend(fontsize=9)

    ax.set_xlabel("Annualised Volatility (%)", fontsize=12)
    ax.set_ylabel("Annualised Return (%)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_frontier_comparison(
    frontiers: dict,
    title: str = "Efficient Frontier Comparison",
) -> Figure:
    """Overlay multiple efficient frontiers on a single axes."""
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.tab10(np.linspace(0, 0.9, len(frontiers)))

    for (label, frontier), color in zip(frontiers.items(), colors):
        ax.plot(
            frontier.volatilities * 100,
            frontier.returns * 100,
            label=label,
            color=color,
            linewidth=2.0,
        )

    ax.set_xlabel("Annualised Volatility (%)", fontsize=12)
    ax.set_ylabel("Annualised Return (%)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig
