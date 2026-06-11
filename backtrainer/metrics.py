from __future__ import annotations

import pandas as pd
import numpy as np


def compute_metrics(
    equity: pd.Series,
    trades: pd.DataFrame,
    initial_cash: float,
) -> dict[str, float]:
    if len(equity) < 1:
        return {
            "total_return": 0.0,
            "cagr": 0.0,
            "volatility": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown": 0.0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
        }

    final_equity = float(equity.iloc[-1])
    total_return = (final_equity - initial_cash) / initial_cash

    days = max(len(equity), 1)
    cagr = (final_equity / initial_cash) ** (252.0 / days) - 1

    log_returns = np.log(equity / equity.shift(1)).dropna()
    volatility = float(log_returns.std()) if len(log_returns) > 0 else 0.0
    sharpe = (
        (float(log_returns.mean()) / volatility) * np.sqrt(252)
        if volatility > 0 and len(log_returns) > 0
        else 0.0
    )

    peak = equity.expanding().max()
    drawdown = (equity - peak) / peak
    max_dd = float(drawdown.min())

    if trades.empty or "pnl" not in trades.columns:
        return {
            "total_return": total_return,
            "cagr": cagr,
            "volatility": volatility,
            "sharpe_ratio": sharpe,
            "max_drawdown": max_dd,
            "win_rate": 0.0,
            "profit_factor": 0.0,
        }

    winning = trades[trades["pnl"] > 0]
    losing = trades[trades["pnl"] < 0]
    win_rate = float(len(winning)) / max(len(trades), 1)

    gross_profit = float(winning["pnl"].sum()) if not winning.empty else 0.0
    gross_loss = float(abs(losing["pnl"].sum())) if not losing.empty else 0.0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else (
        float("inf") if gross_profit > 0 else 0.0
    )

    return {
        "total_return": total_return,
        "cagr": cagr,
        "volatility": volatility,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_dd,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
    }
