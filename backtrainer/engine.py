from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .portfolio import Portfolio
from .strategy import Strategy
from .metrics import compute_metrics


@dataclass
class BacktestResult:
    equity: pd.Series
    trades: pd.DataFrame
    metrics: dict


class Backtest:
    def __init__(
        self,
        strategy_class: type[Strategy],
        data: pd.DataFrame,
        cash: float = 10000.0,
    ):
        self.strategy_class = strategy_class
        self.data = data
        self.cash = cash

    def run(self) -> BacktestResult:
        portfolio = Portfolio(cash=self.cash)
        strategy = self.strategy_class(data=self.data, portfolio=portfolio)
        strategy.init()

        for i in range(len(self.data)):
            bar = self.data.iloc[i]
            portfolio.fill_orders(bar)
            strategy._set_index(i)
            strategy.next()
            portfolio.record_equity(bar)

        equity_series = pd.Series(
            portfolio.equity_history,
            index=self.data.index,
            name="equity",
        )

        trades_df = pd.DataFrame()
        if portfolio.trades:
            records = [
                {
                    "date": t.date,
                    "side": t.side,
                    "price": t.price,
                    "shares": t.shares,
                    "pnl": t.pnl,
                }
                for t in portfolio.trades
            ]
            trades_df = pd.DataFrame(records)

        metrics = compute_metrics(equity_series, trades_df, self.cash)

        return BacktestResult(
            equity=equity_series,
            trades=trades_df,
            metrics=metrics,
        )
