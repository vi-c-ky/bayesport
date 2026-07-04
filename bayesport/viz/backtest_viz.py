"""Backtest performance and drawdown visualisation."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.figure import Figure


def plot_backtest_comparison(
    results: dict,
    title: str = "Walk-Forward Backtest: All Models vs Benchmarks",
    risk_free_rate: float = 0.04,
) -> Figure:
    """
    Four-panel figure: cumulative return, drawdown, Sharpe bar, annual returns.

    Parameters
    ----------
    results : {label: BacktestResults or pd.Series}  daily return series
    """
    import pandas as pd

    fig = plt.figure(figsize=(15, 10))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.30)

    ax_perf = fig.add_subplot(gs[0, :])
    ax_dd = fig.add_subplot(gs[1, 0])
    ax_sharpe = fig.add_subplot(gs[1, 1])

    colors = plt.cm.tab10(np.linspace(0, 0.9, len(results)))
    sharpe_vals: dict[str, float] = {}

    for (label, res), color in zip(results.items(), colors):
        ret = res.returns if hasattr(res, "returns") else res
        cum = (1 + ret).cumprod()
        dd = (cum - cum.cummax()) / cum.cummax()
        ann_ret = float(ret.mean() * 252)
        ann_vol = float(ret.std() * np.sqrt(252))
        sharpe_vals[label] = (ann_ret - risk_free_rate) / ann_vol if ann_vol > 1e-10 else 0.0

        ax_perf.plot(cum.index, cum.values, label=label, color=color, linewidth=1.5)
        ax_dd.plot(dd.index, dd.values * 100, label=label, color=color, linewidth=1.2)

    ax_perf.set_title("Cumulative Returns", fontsize=12)
    ax_perf.set_ylabel("Growth of $1")
    ax_perf.legend(loc="upper left", fontsize=8, ncol=2)
    ax_perf.grid(True, alpha=0.3)

    ax_dd.set_title("Drawdown", fontsize=12)
    ax_dd.set_ylabel("Drawdown (%)")
    ax_dd.grid(True, alpha=0.3)

    labels = list(sharpe_vals.keys())
    sharpes = [sharpe_vals[l] for l in labels]
    bar_colors = list(colors[: len(labels)])
    bars = ax_sharpe.barh(labels, sharpes, color=bar_colors, alpha=0.85)
    ax_sharpe.axvline(x=0, color="black", linewidth=0.8)
    ax_sharpe.set_title("Annualised Sharpe Ratio", fontsize=12)
    ax_sharpe.set_xlabel("Sharpe Ratio")
    ax_sharpe.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    return fig


def plot_drawdown_periods(
    returns,
    label: str = "Portfolio",
) -> Figure:
    """Two-panel: cumulative return on top, shaded drawdown below."""
    import pandas as pd

    ret = returns.returns if hasattr(returns, "returns") else returns
    cum = (1 + ret).cumprod()
    dd = (cum - cum.cummax()) / cum.cummax()

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

    axes[0].plot(cum.index, cum.values, color="#1976D2", linewidth=1.5)
    axes[0].set_title(f"{label} — Cumulative Return", fontsize=12)
    axes[0].set_ylabel("Growth of $1")
    axes[0].grid(True, alpha=0.3)

    axes[1].fill_between(
        dd.index, dd.values * 100, 0, alpha=0.4, color="#F44336", label="Drawdown"
    )
    axes[1].plot(dd.index, dd.values * 100, color="#B71C1C", linewidth=1.0)
    axes[1].set_title(f"{label} — Drawdown", fontsize=12)
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def plot_weight_evolution(
    weights_df,
    title: str = "Portfolio Weight Evolution",
    top_n: int = 10,
) -> Figure:
    """Stacked area chart showing how allocations change over time."""
    import pandas as pd

    w = weights_df if isinstance(weights_df, pd.DataFrame) else weights_df.weights

    # Keep only top_n by mean weight to avoid clutter
    mean_w = w.mean().sort_values(ascending=False)
    top_cols = mean_w.head(top_n).index.tolist()
    w_plot = w[top_cols].resample("W").mean()  # weekly for readability

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.stackplot(
        w_plot.index,
        [w_plot[c].values for c in top_cols],
        labels=top_cols,
        alpha=0.8,
    )
    ax.set_ylabel("Portfolio Weight")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    return fig
