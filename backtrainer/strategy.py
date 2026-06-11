from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from .portfolio import Portfolio


class Strategy:
    def __init__(self, data: pd.DataFrame, portfolio: "Portfolio"):
        self._data = data
        self._portfolio = portfolio
        self._current_index: int | None = None

    def init(self) -> None:
        pass

    def next(self) -> None:
        pass

    def buy(self, frac: float = 1.0) -> None:
        self._portfolio.buy(frac)

    def sell(self, frac: float = 1.0) -> None:
        self._portfolio.sell(frac)

    @property
    def position(self) -> int:
        return self._portfolio.shares

    @property
    def equity(self) -> float:
        if hasattr(self._portfolio, "equity_history") and self._portfolio.equity_history:
            return self._portfolio.equity_history[-1]
        return self._portfolio.cash

    @property
    def data(self) -> pd.DataFrame:
        if self._current_index is not None:
            return self._data.iloc[: self._current_index + 1]
        return self._data

    def _set_index(self, index: int) -> None:
        self._current_index = index
