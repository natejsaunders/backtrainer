# Backtrainer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Python framework for backtesting single-stock trading strategies with custom logic, using daily Yahoo Finance data.

**Architecture:** Bar-by-bar iteration engine where the user extends a `Strategy` base class with `init()` (precompute indicators) and `next()` (per-bar trading decisions). The engine drives a `Portfolio` that tracks cash/shares, fills market orders at next-bar Open, and records daily equity. Metrics and plotting are computed post-run.

**Tech Stack:** Python 3.10+, pandas, numpy, yfinance, matplotlib, pytest

---

### Task 1: Project Scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `backtrainer/__init__.py`
- Create: `tests/conftest.py`
- Create: `tests/__init__.py`

- [ ] **Step 1: Create `pyproject.toml`**

```toml
[build-system]
requires = ["setuptools>=64"]
build-backend = "setuptools.backends._legacy:_Backend"

[project]
name = "backtrainer"
version = "0.1.0"
description = "A stock backtesting framework"
requires-python = ">=3.10"
dependencies = [
    "pandas>=2.0",
    "numpy>=1.24",
    "yfinance>=0.2",
    "matplotlib>=3.7",
]

[project.optional-dependencies]
dev = [
    "pytest>=7.0",
]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 2: Create `backtrainer/__init__.py`**

```python
from .data import DataLoader
from .strategy import Strategy
from .engine import Backtest, BacktestResult
from .portfolio import Trade, Portfolio
from .metrics import compute_metrics
from .plotting import plot_equity
```

- [ ] **Step 3: Create `tests/__init__.py`**

Empty file.

- [ ] **Step 4: Create `tests/conftest.py`**

```python
import pytest
import pandas as pd
import numpy as np


@pytest.fixture
def sample_data():
    dates = pd.date_range("2023-01-02", "2023-01-11", freq="D")
    data = pd.DataFrame({
        "Open":   [100.0, 102.0, 101.0, 103.0, 105.0, 104.0, 106.0, 108.0, 107.0, 109.0],
        "High":   [101.0, 103.0, 102.0, 104.0, 106.0, 105.0, 107.0, 109.0, 108.0, 110.0],
        "Low":    [99.0,  101.0, 100.0, 102.0, 104.0, 103.0, 105.0, 107.0, 106.0, 108.0],
        "Close":  [101.0, 102.0, 102.0, 104.0, 105.0, 105.0, 107.0, 108.0, 108.0, 109.0],
        "Volume": [1000] * 10,
    }, index=dates)
    data.index.name = "Date"
    return data
```

- [ ] **Step 5: Verify scaffolding works**

Run: `python -c "import backtrainer; print('ok')"`
Expected: `ok`

Run: `pip install -e ".[dev]"` (installs in editable mode)

- [ ] **Step 6: Commit**

```bash
git init && git add pyproject.toml backtrainer/ tests/
git commit -m "chore: project scaffolding"
```

---

### Task 2: Portfolio Module

**Files:**
- Create: `backtrainer/portfolio.py`
- Create: `tests/test_portfolio.py`

- [ ] **Step 1: Write the failing tests**

```python
import pytest
import pandas as pd
import math
from datetime import datetime
from backtrainer.portfolio import Trade, Portfolio


class TestTrade:
    def test_trade_dataclass(self):
        t = Trade(date=datetime(2023, 1, 5), side="buy", price=100.0, shares=50, pnl=0.0)
        assert t.date == datetime(2023, 1, 5)
        assert t.side == "buy"
        assert t.price == 100.0
        assert t.shares == 50
        assert t.pnl == 0.0


class TestPortfolio:
    def test_initial_state(self):
        p = Portfolio(cash=10000)
        assert p.cash == 10000
        assert p.shares == 0
        assert p.avg_cost == 0.0
        assert p.equity_history == []
        assert p.trades == []
        assert p._buy_pending is None
        assert p._sell_pending is None

    def test_buy_sets_pending(self):
        p = Portfolio(cash=10000)
        p.buy(frac=0.5)
        assert p._buy_pending == 0.5

    def test_sell_sets_pending(self):
        p = Portfolio(cash=10000)
        p.shares = 100
        p.avg_cost = 50.0
        p.sell(frac=1.0)
        assert p._sell_pending == 1.0

    def test_fill_buy_reduces_cash_adds_shares(self, sample_data):
        p = Portfolio(cash=10000)
        p.buy(frac=1.0)
        bar = sample_data.iloc[1]  # Open=102
        p.fill_orders(bar)
        expected_shares = int(10000 // 102)  # 98
        expected_cash = 10000 - 98 * 102  # 4
        assert p.shares == expected_shares
        assert p.cash == expected_cash
        assert len(p.trades) == 1
        assert p.trades[0].side == "buy"
        assert p.trades[0].price == 102.0
        assert p.trades[0].shares == expected_shares
        assert p.trades[0].pnl == 0.0

    def test_fill_buy_nothing_pending(self, sample_data):
        p = Portfolio(cash=10000)
        p.fill_orders(sample_data.iloc[0])
        assert p.cash == 10000
        assert p.shares == 0

    def test_fill_sell_increases_cash_reduces_shares(self, sample_data):
        p = Portfolio(cash=0)
        p.shares = 100
        p.avg_cost = 50.0
        p.sell(frac=1.0)
        bar = sample_data.iloc[2]  # Open=101
        p.fill_orders(bar)
        expected_proceeds = 100 * 101  # 10100
        expected_pnl = 100 * (101 - 50)  # 5100
        assert p.cash == expected_proceeds
        assert p.shares == 0
        assert p.avg_cost == 0.0
        assert len(p.trades) == 1
        assert p.trades[0].side == "sell"
        assert p.trades[0].price == 101.0
        assert p.trades[0].shares == 100
        assert p.trades[0].pnl == expected_pnl

    def test_partial_sell(self, sample_data):
        p = Portfolio(cash=0)
        p.shares = 100
        p.avg_cost = 50.0
        p.sell(frac=0.5)
        bar = sample_data.iloc[2]  # Open=101
        p.fill_orders(bar)
        expected_shares = int(math.ceil(100 * 0.5))  # 50
        assert p.shares == 50
        assert p.avg_cost == 50.0
        assert len(p.trades) == 1
        assert p.trades[0].shares == expected_shares

    def test_partial_buy(self, sample_data):
        p = Portfolio(cash=10000)
        p.buy(frac=0.5)
        bar = sample_data.iloc[1]  # Open=102
        p.fill_orders(bar)
        available = 10000 * 0.5  # 5000
        expected_shares = int(5000 // 102)  # 49
        expected_cash = 10000 - 49 * 102  # 5002
        assert p.shares == expected_shares
        assert p.cash == expected_cash

    def test_avg_cost_after_multiple_buys(self, sample_data):
        p = Portfolio(cash=20000)
        p.buy(frac=1.0)
        p.fill_orders(sample_data.iloc[0])  # Open=100, buys 200 shares
        assert p.shares == 200
        assert p.avg_cost == 100.0
        assert p.cash == 0

        p.cash = 20000
        p._buy_pending = None
        p.buy(frac=1.0)
        p.fill_orders(sample_data.iloc[1])  # Open=102, buys 196 shares
        assert p.shares == 396
        # avg_cost = (200*100 + 196*102) / 396
        expected_avg = (200 * 100 + 196 * 102) / 396
        assert p.avg_cost == pytest.approx(expected_avg)

    def test_record_equity(self, sample_data):
        p = Portfolio(cash=10000)
        p.shares = 50
        p.cash = 5000
        p.record_equity(sample_data.iloc[0])  # Close=101
        expected_equity = 5000 + 50 * 101  # 10050
        assert p.equity_history == [expected_equity]

    def test_fill_buy_then_sell_full_pnl(self, sample_data):
        p = Portfolio(cash=10000)
        p.buy(frac=1.0)
        p.fill_orders(sample_data.iloc[1])  # Buy at 102, 98 shares
        assert p.shares == 98
        assert p.cash == 4

        p.sell(frac=1.0)
        p.fill_orders(sample_data.iloc[3])  # Sell at 103
        expected_pnl = 98 * (103 - 102)  # 98
        assert p.cash == 4 + 98 * 103  # 10098
        assert p.shares == 0
        assert p.trades[1].pnl == expected_pnl

    def test_fill_buy_insufficient_cash(self, sample_data):
        p = Portfolio(cash=1)
        p.buy(frac=1.0)
        p.fill_orders(sample_data.iloc[0])  # Open=100
        assert p.shares == 0  # Not enough cash for even 1 share
        assert p.cash == 1

    def test_fill_sell_no_shares(self, sample_data):
        p = Portfolio(cash=10000)
        p.sell(frac=1.0)
        p.fill_orders(sample_data.iloc[0])
        assert p.cash == 10000
        assert p.shares == 0
        assert len(p.trades) == 0

    def test_reset_avg_cost_after_full_sell(self, sample_data):
        p = Portfolio(cash=10000)
        p.buy(frac=1.0)
        p.fill_orders(sample_data.iloc[0])  # Buy at 100
        assert p.avg_cost == 100.0
        p.sell(frac=1.0)
        p.fill_orders(sample_data.iloc[1])  # Sell at 102
        assert p.avg_cost == 0.0
        assert p.shares == 0

    def test_pending_cleared_after_fill(self, sample_data):
        p = Portfolio(cash=10000)
        p.buy(frac=1.0)
        p.fill_orders(sample_data.iloc[0])
        assert p._buy_pending is None
        p.sell(frac=1.0)
        p.fill_orders(sample_data.iloc[1])
        assert p._sell_pending is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_portfolio.py -v`
Expected: ModuleNotFoundError / ImportError (portfolio.py doesn't exist yet)

- [ ] **Step 3: Write minimal implementation**

```python
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Union

import pandas as pd


@dataclass
class Trade:
    date: Optional[datetime]:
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_portfolio.py -v`
Expected: all tests pass

- [ ] **Step 5: Commit**

```bash
git add backtrainer/portfolio.py tests/test_portfolio.py
git commit -m "feat: portfolio module with order filling and trade tracking"
```

---

### Task 3: Strategy Base Class

**Files:**
- Create: `backtrainer/strategy.py`
- Create: `tests/test_strategy.py`

- [ ] **Step 1: Write the failing tests**

```python
import pytest
import pandas as pd
from backtrainer.portfolio import Portfolio
from backtrainer.strategy import Strategy


class TestStrategy:
    def test_init_and_next_are_callable(self, sample_data):
        portfolio = Portfolio(cash=10000)
        strategy = Strategy(data=sample_data, portfolio=portfolio)
        strategy.init()
        strategy._set_index(0)
        strategy.next()

    def test_buy_delegates_to_portfolio(self, sample_data):
        portfolio = Portfolio(cash=10000)
        strategy = Strategy(data=sample_data, portfolio=portfolio)
        strategy.buy(frac=0.5)
        assert portfolio._buy_pending == 0.5

    def test_sell_delegates_to_portfolio(self, sample_data):
        portfolio = Portfolio(cash=10000)
        portfolio.shares = 100
        portfolio.avg_cost = 50.0
        strategy = Strategy(data=sample_data, portfolio=portfolio)
        strategy.sell(frac=0.25)
        assert portfolio._sell_pending == 0.25

    def test_position_property(self, sample_data):
        portfolio = Portfolio(cash=10000)
        strategy = Strategy(data=sample_data, portfolio=portfolio)
        assert strategy.position == 0
        portfolio.shares = 50
        assert strategy.position == 50

    def test_equity_property(self, sample_data):
        portfolio = Portfolio(cash=10000)
        strategy = Strategy(data=sample_data, portfolio=portfolio)
        assert strategy.equity == 10000

    def test_data_in_init_is_full_dataframe(self, sample_data):
        portfolio = Portfolio(cash=10000)
        strategy = Strategy(data=sample_data, portfolio=portfolio)
        strategy.init()
        assert len(strategy.data) == len(sample_data)

    def test_data_in_next_is_sliced(self, sample_data):
        portfolio = Portfolio(cash=10000)
        strategy = Strategy(data=sample_data, portfolio=portfolio)
        strategy.init()
        strategy._set_index(2)
        strategy.next()
        assert len(strategy.data) == 3  # rows 0, 1, 2

    def test_data_slice_grows_with_index(self, sample_data):
        portfolio = Portfolio(cash=10000)
        strategy = Strategy(data=sample_data, portfolio=portfolio)
        strategy.init()
        strategy._set_index(0)
        assert len(strategy.data) == 1
        strategy._set_index(1)
        assert len(strategy.data) == 2

    def test_custom_strategy_calls_buy_on_first_bar(self, sample_data):
        class BuyFirstBar(Strategy):
            def init(self):
                pass
            def next(self):
                if len(self.data) == 1:
                    self.buy()

        portfolio = Portfolio(cash=10000)
        strategy = BuyFirstBar(data=sample_data, portfolio=portfolio)
        strategy.init()
        strategy._set_index(0)
        strategy.next()
        assert portfolio._buy_pending == 1.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_strategy.py -v`
Expected: ImportError (module doesn't exist)

- [ ] **Step 3: Write minimal implementation**

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_strategy.py -v`
Expected: all tests pass

- [ ] **Step 5: Commit**

```bash
git add backtrainer/strategy.py tests/test_strategy.py
git commit -m "feat: strategy base class with init/next API"
```

---

### Task 4: Data Loader

**Files:**
- Create: `backtrainer/data.py`
- Create: `tests/test_data.py`

- [ ] **Step 1: Write the failing tests**

```python
import pytest
import pandas as pd
from unittest.mock import patch, MagicMock
from backtrainer.data import DataLoader


class TestDataLoader:
    def test_fetch_returns_dataframe(self):
        mock_ticker = MagicMock()
        mock_history = pd.DataFrame({
            "Open": [100.0],
            "High": [101.0],
            "Low": [99.0],
            "Close": [100.5],
            "Volume": [1000],
        })
        mock_ticker.history.return_value = mock_history

        mock_yf = MagicMock()
        mock_yf.Ticker.return_value = mock_ticker

        with patch("backtrainer.data.yf", mock_yf):
            df = DataLoader.fetch("AAPL", start="2023-01-01", end="2023-01-10")

        assert isinstance(df, pd.DataFrame)
        assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
        assert df.index.name == "Date"
        assert df["Open"].iloc[0] == 100.0

    def test_fetch_expected_columns(self):
        mock_ticker = MagicMock()
        mock_history = pd.DataFrame({
            "Open": [100.0, 101.0],
            "High": [101.0, 102.0],
            "Low": [99.0, 100.0],
            "Close": [100.5, 101.5],
            "Volume": [1000, 1500],
        })
        mock_ticker.history.return_value = mock_history

        mock_yf = MagicMock()
        mock_yf.Ticker.return_value = mock_ticker

        with patch("backtrainer.data.yf", mock_yf):
            df = DataLoader.fetch("AAPL", start="2023-01-01", end="2023-01-10")

        assert len(df) == 2
        assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]

    def test_fetch_with_no_data_returns_empty(self):
        mock_ticker = MagicMock()
        mock_history = pd.DataFrame()
        mock_ticker.history.return_value = mock_history

        mock_yf = MagicMock()
        mock_yf.Ticker.return_value = mock_ticker

        with patch("backtrainer.data.yf", mock_yf):
            df = DataLoader.fetch("INVALID", start="2023-01-01", end="2023-01-10")

        assert df.empty
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_data.py -v`
Expected: ImportError (module doesn't exist)

- [ ] **Step 3: Write minimal implementation**

```python
from __future__ import annotations

import pandas as pd
import yfinance as yf


class DataLoader:
    REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]

    @classmethod
    def fetch(
        cls,
        symbol: str,
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        ticker = yf.Ticker(symbol)
        history = ticker.history(start=start, end=end)

        if history.empty:
            return pd.DataFrame()

        result = pd.DataFrame()
        for col in cls.REQUIRED_COLUMNS:
            if col in history.columns:
                result[col] = history[col].astype(float)
            else:
                result[col] = 0.0

        result.index.name = "Date"
        return result
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_data.py -v`
Expected: all tests pass

- [ ] **Step 5: Commit**

```bash
git add backtrainer/data.py tests/test_data.py
git commit -m "feat: data loader with yfinance integration"
```

---

### Task 5: Engine Module

**Files:**
- Create: `backtrainer/engine.py`
- Create: `tests/test_engine.py`

- [ ] **Step 1: Write the failing tests**

```python
import pytest
import pandas as pd
from backtrainer.engine import Backtest, BacktestResult
from backtrainer.strategy import Strategy


@pytest.fixture
def buy_and_hold_strategy():
    class BuyAndHold(Strategy):
        def init(self):
            pass
        def next(self):
            if self.position == 0:
                self.buy()
    return BuyAndHold


@pytest.fixture
def sell_on_first_bar_strategy():
    class SellFirstBar(Strategy):
        def init(self):
            pass
        def next(self):
            if len(self.data) == 1 and self.position == 0:
                self.buy()
            elif len(self.data) == 2 and self.position > 0:
                self.sell()
    return SellFirstBar


@pytest.fixture
def no_trade_strategy():
    class NoTrade(Strategy):
        def init(self):
            pass
        def next(self):
            pass
    return NoTrade


class TestBacktest:
    def test_run_returns_backtest_result(self, sample_data, buy_and_hold_strategy):
        bt = Backtest(buy_and_hold_strategy, sample_data, cash=10000)
        result = bt.run()
        assert isinstance(result, BacktestResult)

    def test_result_has_equity_series(self, sample_data, buy_and_hold_strategy):
        bt = Backtest(buy_and_hold_strategy, sample_data, cash=10000)
        result = bt.run()
        assert isinstance(result.equity, pd.Series)
        assert len(result.equity) == len(sample_data)
        assert result.equity.name == "equity"

    def test_result_has_trades_dataframe(self, sample_data, buy_and_hold_strategy):
        bt = Backtest(buy_and_hold_strategy, sample_data, cash=10000)
        result = bt.run()
        assert isinstance(result.trades, pd.DataFrame)
        assert len(result.trades) > 0

    def test_buy_and_hold_buys_on_first_signal(self, sample_data, buy_and_hold_strategy):
        bt = Backtest(buy_and_hold_strategy, sample_data, cash=10000)
        result = bt.run()
        assert result.trades.iloc[0]["side"] == "buy"
        # First fill at day 2 Open = 102
        assert result.trades.iloc[0]["price"] == 102.0
        expected_shares = int(10000 // 102)
        assert result.trades.iloc[0]["shares"] == expected_shares

    def test_buy_then_sell_records_two_trades(self, sample_data, sell_on_first_bar_strategy):
        bt = Backtest(sell_on_first_bar_strategy, sample_data, cash=10000)
        result = bt.run()
        assert len(result.trades) == 2
        assert result.trades.iloc[0]["side"] == "buy"
        assert result.trades.iloc[1]["side"] == "sell"

    def test_no_trades_returns_empty_trades(self, sample_data, no_trade_strategy):
        bt = Backtest(no_trade_strategy, sample_data, cash=10000)
        result = bt.run()
        assert result.trades.empty

    def test_equity_start_value(self, sample_data, no_trade_strategy):
        bt = Backtest(no_trade_strategy, sample_data, cash=10000)
        result = bt.run()
        assert result.equity.iloc[0] == 10000

    def test_buy_and_hold_equity_tracks_close(self, sample_data, buy_and_hold_strategy):
        bt = Backtest(buy_and_hold_strategy, sample_data, cash=10000)
        result = bt.run()
        # Bought 98 shares at 102, cash = 4
        # Equity[1] = 4 + 98 * Close[1] = 4 + 98 * 102 = 10000
        # Equity[2] = 4 + 98 * Close[2] = 4 + 98 * 102 = 10000
        # ...
        first_trade = result.trades.iloc[0]
        expected_shares = first_trade["shares"]
        cash_left = 10000 - expected_shares * 102.0
        for i in range(len(sample_data)):
            expected_equity = cash_left + expected_shares * sample_data["Close"].iloc[i]
            assert result.equity.iloc[i] == pytest.approx(expected_equity)

    def test_result_has_metrics_dict(self, sample_data, buy_and_hold_strategy):
        bt = Backtest(buy_and_hold_strategy, sample_data, cash=10000)
        result = bt.run()
        assert isinstance(result.metrics, dict)
        assert "total_return" in result.metrics
        assert "sharpe_ratio" in result.metrics
        assert "max_drawdown" in result.metrics

    def test_strategy_init_called_once(self, sample_data):
        call_count = {"init": 0, "next": 0}

        class CountingStrategy(Strategy):
            def init(self):
                call_count["init"] += 1
            def next(self):
                call_count["next"] += 1

        bt = Backtest(CountingStrategy, sample_data, cash=10000)
        bt.run()
        assert call_count["init"] == 1
        assert call_count["next"] == len(sample_data)

    def test_equity_records_daily_value(self, sample_data, buy_and_hold_strategy):
        bt = Backtest(buy_and_hold_strategy, sample_data, cash=10000)
        result = bt.run()
        assert len(result.equity) == len(sample_data)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_engine.py -v`
Expected: ImportError (engine.py doesn't exist)

- [ ] **Step 3: Write minimal implementation**

```python
from __future__ import annotations

from dataclasses import dataclass, field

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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_engine.py -v`
Expected: all tests pass

- [ ] **Step 5: Commit**

```bash
git add backtrainer/engine.py tests/test_engine.py
git commit -m "feat: backtest engine with bar-by-bar iteration"
```

---

### Task 6: Metrics Module

**Files:**
- Create: `backtrainer/metrics.py`
- Create: `tests/test_metrics.py`

- [ ] **Step 1: Write the failing tests**

```python
import pytest
import pandas as pd
import numpy as np
from backtrainer.metrics import compute_metrics


class TestMetrics:
    def test_total_return_positive(self):
        equity = pd.Series([10000, 11000, 12100])
        trades = pd.DataFrame()
        metrics = compute_metrics(equity, trades, initial_cash=10000)
        assert metrics["total_return"] == pytest.approx(0.21)

    def test_total_return_negative(self):
        equity = pd.Series([10000, 9000, 8100])
        trades = pd.DataFrame()
        metrics = compute_metrics(equity, trades, initial_cash=10000)
        assert metrics["total_return"] == pytest.approx(-0.19)

    def test_total_return_zero(self):
        equity = pd.Series([10000, 10000, 10000])
        trades = pd.DataFrame()
        metrics = compute_metrics(equity, trades, initial_cash=10000)
        assert metrics["total_return"] == pytest.approx(0.0)

    def test_cagr(self):
        # 252 trading days, 10% return
        initial = 10000
        final = 11000
        equity = pd.Series([initial, final])
        trades = pd.DataFrame()
        metrics = compute_metrics(equity, trades, initial_cash=initial)
        cagr = (final / initial) ** (252 / 2) - 1
        assert metrics["cagr"] == pytest.approx(cagr)

    def test_sharpe_ratio_positive(self):
        # Steady upward trend: positive daily returns
        equity = pd.Series([10000, 10100, 10200, 10300, 10400, 10500])
        trades = pd.DataFrame()
        metrics = compute_metrics(equity, trades, initial_cash=10000)
        log_returns = np.log(equity / equity.shift(1)).dropna()
        expected_sharpe = log_returns.mean() / log_returns.std() * np.sqrt(252)
        assert metrics["sharpe_ratio"] == pytest.approx(expected_sharpe)

    def test_sharpe_ratio_zero_volatility(self):
        equity = pd.Series([10000, 10000, 10000])
        trades = pd.DataFrame()
        metrics = compute_metrics(equity, trades, initial_cash=10000)
        assert metrics["sharpe_ratio"] == 0.0

    def test_max_drawdown(self):
        # Peak 120, trough 90
        equity = pd.Series([100, 110, 120, 90, 100, 105])
        trades = pd.DataFrame()
        metrics = compute_metrics(equity, trades, initial_cash=100)
        assert metrics["max_drawdown"] == pytest.approx(-0.25)

    def test_max_drawdown_strictly_positive(self):
        equity = pd.Series([100, 110, 120, 130])
        trades = pd.DataFrame()
        metrics = compute_metrics(equity, trades, initial_cash=100)
        assert metrics["max_drawdown"] <= 0.0

    def test_volatility(self):
        equity = pd.Series([100, 101, 102, 103, 104, 105])
        trades = pd.DataFrame()
        metrics = compute_metrics(equity, trades, initial_cash=100)
        log_returns = np.log(equity / equity.shift(1)).dropna()
        assert metrics["volatility"] == pytest.approx(log_returns.std())

    def test_win_rate_all_winning(self):
        equity = pd.Series([10000, 10000])
        trades = pd.DataFrame({
            "pnl": [100.0, 50.0, 25.0],
        })
        metrics = compute_metrics(equity, trades, initial_cash=10000)
        assert metrics["win_rate"] == 1.0

    def test_win_rate_mixed(self):
        equity = pd.Series([10000, 10000])
        trades = pd.DataFrame({
            "pnl": [100.0, -50.0, 25.0, -10.0],
        })
        metrics = compute_metrics(equity, trades, initial_cash=10000)
        assert metrics["win_rate"] == 0.5

    def test_win_rate_no_trades(self):
        equity = pd.Series([10000, 10000])
        trades = pd.DataFrame()
        metrics = compute_metrics(equity, trades, initial_cash=10000)
        assert metrics["win_rate"] == 0.0

    def test_profit_factor(self):
        equity = pd.Series([10000, 10000])
        trades = pd.DataFrame({
            "pnl": [100.0, 50.0, -30.0, -20.0],
        })
        metrics = compute_metrics(equity, trades, initial_cash=10000)
        assert metrics["profit_factor"] == pytest.approx(150.0 / 50.0)

    def test_profit_factor_no_losing_trades(self):
        equity = pd.Series([10000, 10000])
        trades = pd.DataFrame({
            "pnl": [100.0, 50.0],
        })
        metrics = compute_metrics(equity, trades, initial_cash=10000)
        assert metrics["profit_factor"] == float("inf")

    def test_profit_factor_no_trades(self):
        equity = pd.Series([10000, 10000])
        trades = pd.DataFrame()
        metrics = compute_metrics(equity, trades, initial_cash=10000)
        assert metrics["profit_factor"] == 0.0

    def test_returns_dict_with_all_keys(self):
        equity = pd.Series([10000, 11000])
        trades = pd.DataFrame({"pnl": [100.0]})
        metrics = compute_metrics(equity, trades, initial_cash=10000)
        expected_keys = {
            "total_return", "cagr", "volatility", "sharpe_ratio",
            "max_drawdown", "win_rate", "profit_factor",
        }
        assert set(metrics.keys()) == expected_keys
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_metrics.py -v`
Expected: ImportError (metrics.py doesn't exist)

- [ ] **Step 3: Write minimal implementation**

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_metrics.py -v`
Expected: all tests pass

- [ ] **Step 5: Commit**

```bash
git add backtrainer/metrics.py tests/test_metrics.py
git commit -m "feat: metrics module with performance calculations"
```

---

### Task 7: Plotting Module

**Files:**
- Create: `backtrainer/plotting.py`
- Create: `tests/test_plotting.py`

- [ ] **Step 1: Write the failing tests**

```python
import pytest
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for testing

from backtrainer.plotting import plot_equity


class TestPlotting:
    def test_plot_equity_returns_figure(self):
        equity = pd.Series([10000, 11000, 12000, 11500, 12500])
        fig = plot_equity(equity)
        assert fig is not None

    def test_plot_equity_with_empty_series(self):
        equity = pd.Series([], dtype=float)
        with pytest.raises(ValueError, match="equity series is empty"):
            plot_equity(equity)

    def test_plot_equity_with_trades(self):
        equity = pd.Series([10000, 11000, 12000, 11500, 12500])
        trades = pd.DataFrame({
            "date": pd.to_datetime(["2023-01-02", "2023-01-04"]),
            "side": ["buy", "sell"],
            "price": [100.0, 110.0],
        })
        fig = plot_equity(equity, trades)
        assert fig is not None

    def test_plot_equity_two_subplots(self):
        equity = pd.Series([10000, 11000, 12000, 11500, 12500])
        fig = plot_equity(equity)
        assert len(fig.axes) == 2

    def test_plot_equity_index_as_date(self):
        dates = pd.date_range("2023-01-01", periods=5, freq="D")
        equity = pd.Series([10000, 11000, 12000, 11500, 12500], index=dates)
        fig = plot_equity(equity)
        assert fig is not None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_plotting.py -v`
Expected: ImportError (plotting.py doesn't exist)

- [ ] **Step 3: Write minimal implementation**

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_plotting.py -v`
Expected: all tests pass

- [ ] **Step 5: Commit**

```bash
git add backtrainer/plotting.py tests/test_plotting.py
git commit -m "feat: plotting module with equity curve and drawdown"
```

---

### Task 8: Examples

**Files:**
- Create: `examples/sma_crossover.py`
- Create: `examples/mean_reversion.py`

- [ ] **Step 1: Create SMA crossover example**

```python
"""SMA crossover strategy: buy when close crosses above SMA20, sell when below SMA50."""

from backtrainer import DataLoader, Strategy, Backtest


class SmaCrossover(Strategy):
    def init(self):
        self.data["sma20"] = self.data["Close"].rolling(20).mean()
        self.data["sma50"] = self.data["Close"].rolling(50).mean()

    def next(self):
        if self.position == 0:
            if self.data.Close.iloc[-1] > self.data.sma20.iloc[-1]:
                self.buy()
        else:
            if self.data.Close.iloc[-1] < self.data.sma50.iloc[-1]:
                self.sell()


if __name__ == "__main__":
    data = DataLoader.fetch("AAPL", start="2020-01-01", end="2023-12-31")
    bt = Backtest(SmaCrossover, data, cash=10000)
    result = bt.run()

    print("Metrics:")
    for key, value in result.metrics.items():
        print(f"  {key}: {value:.4f}")
    print(f"\nTrades: {len(result.trades)}")
    print(f"Final equity: ${result.equity.iloc[-1]:.2f}")

    fig = plot_equity(result.equity, result.trades)
    fig.savefig("sma_crossover_result.png")
```

- [ ] **Step 2: Create mean reversion example**

```python
"""Mean reversion strategy: buy when RSI < 30, sell when RSI > 70."""

import numpy as np
import pandas as pd
from backtrainer import DataLoader, Strategy, Backtest, plot_equity


def compute_rsi(series: np.ndarray, period: int = 14) -> np.ndarray:
    deltas = np.diff(series)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = np.convolve(gains, np.ones(period) / period, mode="valid")
    avg_loss = np.convolve(losses, np.ones(period) / period, mode="valid")
    rs = avg_gain / np.where(avg_loss == 0, 1e-10, avg_loss)
    rsi = 100 - (100 / (1 + rs))
    # Pad front with NaN
    return np.concatenate([np.full(period, np.nan), rsi])


class MeanReversion(Strategy):
    def init(self):
        closes = self.data["Close"].values
        self.data["rsi"] = compute_rsi(closes, period=14)

    def next(self):
        current_rsi = self.data.rsi.iloc[-1]
        if pd.isna(current_rsi):
            return

        if self.position == 0 and current_rsi < 30:
            self.buy()
        elif self.position > 0 and current_rsi > 70:
            self.sell()


if __name__ == "__main__":
    data = DataLoader.fetch("AAPL", start="2020-01-01", end="2023-12-31")
    bt = Backtest(MeanReversion, data, cash=10000)
    result = bt.run()

    print("Metrics:")
    for key, value in result.metrics.items():
        print(f"  {key}: {value:.4f}")
    print(f"\nTrades: {len(result.trades)}")
    print(f"Final equity: ${result.equity.iloc[-1]:.2f}")

    fig = plot_equity(result.equity, result.trades)
    fig.savefig("mean_reversion_result.png")
```

- [ ] **Step 3: Run examples to verify they parse**

Run: `python -c "import examples.sma_crossover; print('sma_crossover ok')"`
Expected: `sma_crossover ok`

Run: `python -c "import examples.mean_reversion; print('mean_reversion ok')"`
Expected: `mean_reversion ok`

- [ ] **Step 4: Commit**

```bash
git add examples/
git commit -m "feat: example strategies (SMA crossover, mean reversion)"
```

---

### Task 9: Full Test Suite & Final Verification

- [ ] **Step 1: Run full test suite**

Run: `pytest tests/ -v`
Expected: all tests pass

- [ ] **Step 2: Run import verification**

Run: `python -c "from backtrainer import DataLoader, Strategy, Backtest, BacktestResult, Trade, Portfolio, compute_metrics, plot_equity; print('All imports ok')"`
Expected: `All imports ok`
