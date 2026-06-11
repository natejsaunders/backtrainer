from __future__ import annotations

import pandas as pd


def compute_metrics(
    equity: pd.Series,
    trades: pd.DataFrame,
    initial_cash: float,
) -> dict:
    total_return = (equity.iloc[-1] - initial_cash) / initial_cash
    daily_returns = equity.pct_change().dropna()
    sharpe_ratio = float(daily_returns.mean() / daily_returns.std() * (252**0.5)) if len(daily_returns) > 0 and daily_returns.std() > 0 else 0.0
    peak = equity.expanding().max()
    drawdown = (equity - peak) / peak
    max_drawdown = float(drawdown.min())
    return {
        "total_return": total_return,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown": max_drawdown,
    }
