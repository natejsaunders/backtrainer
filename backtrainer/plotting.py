from __future__ import annotations

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.figure import Figure


def plot_equity(
    equity: pd.Series,
    trades: pd.DataFrame | None = None,
) -> Figure:
    if len(equity) == 0:
        raise ValueError("equity series is empty")

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 8),
        gridspec_kw={"height_ratios": [3, 1]},
    )

    ax1.plot(equity.index, equity.values, color="blue", linewidth=1.5)
    ax1.set_ylabel("Portfolio Value ($)")
    ax1.set_title("Equity Curve")
    ax1.grid(True, alpha=0.3)

    if trades is not None and not trades.empty and "date" in trades.columns:
        buy_trades = trades[trades["side"] == "buy"]
        sell_trades = trades[trades["side"] == "sell"]

        for _, t in buy_trades.iterrows():
            date = t["date"]
            if date in equity.index:
                ax1.scatter(date, equity.loc[date], color="green", s=50, zorder=5)

        for _, t in sell_trades.iterrows():
            date = t["date"]
            if date in equity.index:
                ax1.scatter(date, equity.loc[date], color="red", s=50, zorder=5)

        if not buy_trades.empty:
            ax1.scatter([], [], color="green", s=50, label="Buy", zorder=5)
        if not sell_trades.empty:
            ax1.scatter([], [], color="red", s=50, label="Sell", zorder=5)
        if not buy_trades.empty or not sell_trades.empty:
            ax1.legend()

    peak = equity.expanding().max()
    drawdown = ((equity - peak) / peak) * 100

    ax2.fill_between(drawdown.index, 0, drawdown.values, color="red", alpha=0.3)
    ax2.plot(drawdown.index, drawdown.values, color="red", linewidth=1)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig
