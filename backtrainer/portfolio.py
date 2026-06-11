from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Union

import pandas as pd


@dataclass
class Trade:
    date: Optional[datetime]
    side: str
    price: float
    shares: int
    pnl: float


class Portfolio:
    def __init__(self, cash: float = 10000.0):
        self.initial_cash = cash
        self.cash = cash
        self.shares: int = 0
        self.avg_cost: float = 0.0
        self.equity_history: List[float] = []
        self.trades: List[Trade] = []
        self._buy_pending: Optional[float] = None
        self._sell_pending: Optional[float] = None

    def buy(self, frac: float = 1.0) -> None:
        self._buy_pending = frac

    def sell(self, frac: float = 1.0) -> None:
        self._sell_pending = frac

    def fill_orders(self, bar: Union[pd.Series, pd.DataFrame]) -> None:
        price = float(bar["Open"])

        if self._buy_pending is not None:
            frac = self._buy_pending
            available = self.cash * frac
            shares_to_buy = int(available // price)
            if shares_to_buy > 0:
                cost = shares_to_buy * price
                total_cost = self.avg_cost * self.shares + cost
                self.shares += shares_to_buy
                self.cash -= cost
                self.avg_cost = total_cost / self.shares
                self.trades.append(Trade(
                    date=bar.name if hasattr(bar, "name") else None,
                    side="buy",
                    price=price,
                    shares=shares_to_buy,
                    pnl=0.0,
                ))
            self._buy_pending = None

        if self._sell_pending is not None:
            frac = self._sell_pending
            shares_to_sell = int(math.ceil(self.shares * frac))
            if shares_to_sell > 0:
                proceeds = shares_to_sell * price
                cost_basis = shares_to_sell * self.avg_cost
                realized_pnl = proceeds - cost_basis
                self.shares -= shares_to_sell
                self.cash += proceeds
                self.trades.append(Trade(
                    date=bar.name if hasattr(bar, "name") else None,
                    side="sell",
                    price=price,
                    shares=shares_to_sell,
                    pnl=realized_pnl,
                ))
                if self.shares == 0:
                    self.avg_cost = 0.0
            self._sell_pending = None

    def record_equity(self, bar: Union[pd.Series, pd.DataFrame]) -> float:
        equity = self.cash + self.shares * float(bar["Close"])
        self.equity_history.append(equity)
        return equity
