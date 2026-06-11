# Backtrainer: A Stock Backtesting Framework

**Date:** 2026-06-11
**Status:** Draft

## Overview

Backtrainer is a Python framework for backtesting single-stock trading strategies
using daily OHLCV data from Yahoo Finance. The user writes custom entry/exit logic
in a `Strategy` subclass and the framework handles data loading, simulation,
performance metrics, and plotting.

## Architecture

### Modules

| Module | Responsibility |
|--------|---------------|
| `data.py` | Fetch & normalize Yahoo Finance daily OHLCV data with disk caching |
| `strategy.py` | Abstract base class the user extends with `init()` and `next()` |
| `engine.py` | Bar-by-bar iteration loop driving the simulation |
| `portfolio.py` | Tracks cash, shares, fills orders, records daily equity |
| `metrics.py` | Computes Sharpe, CAGR, max drawdown, win rate from equity curve + trades |
| `plotting.py` | Equity curve + drawdown charts (matplotlib) |

### Data Flow

```
DataLoader.fetch("AAPL") -> DataFrame with OHLCV columns

Backtest.run():
  strategy.init()          -> user precomputes indicators
  for each bar (date):
    strategy.next()        -> user calls self.buy() / self.sell()
    portfolio.execute()    -> fills, updates cash/shares
    portfolio.record()     -> log daily equity

result.plot() / result.metrics()
```

## Strategy API

### User-Facing Interface

```python
class MyStrategy(Strategy):
    def init(self):
        self.data["sma20"] = self.data["Close"].rolling(20).mean()
        self.data["sma50"] = self.data["Close"].rolling(50).mean()

    def next(self):
        if self.position == 0:
            if self.data.Close[-1] > self.data.sma20[-1]:
                self.buy()
        elif self.data.Close[-1] < self.data.sma50[-1]:
            self.sell()
```

### API Surface

- `self.position` - int, current shares held (positive = long, 0 = flat)
- `self.buy(frac=1.0)` - place buy order for `frac` of available cash
- `self.sell(frac=1.0)` - place sell order for `frac` of held shares
- `self.data` - in `init()`, the full DataFrame; in `next()`, aliased to current slice
- `self.equity` - current portfolio value (cash + shares * close)

### v1 Constraints

- Long-only strategies only (no short selling)
- Market orders only (no limit/stop orders)
- Orders fill at next bar's Open price
- Single instrument per backtest run

## Portfolio & Engine

### Portfolio

- `cash: float` - starting cash (default $10,000)
- `shares: int` - current shares held
- `equity_history: List[float]` - daily portfolio value
- `trades: List[Trade]` - recorded trades as dataclass: (date, side, price, shares, pnl)

### Engine Loop

```
for i in range(len(self.data)):
    self._current_idx = i
    self.strategy.next()
    self.portfolio.fill_orders(self.data.iloc[i])
    self.portfolio.record_equity(self.data.iloc[i])
```

### Fill Rules

- `buy(frac)` -> next bar Open, shares = floor(cash * frac / price)
- `sell(frac)` -> next bar Open, shares = ceil(position * frac)

### BacktestResult

Returned dataclass containing:
- `.metrics` - dict of performance statistics
- `.equity` - pandas Series of daily portfolio value
- `.trades` - pandas DataFrame of individual trades

## Metrics

| Metric | Formula |
|--------|---------|
| Total Return | `(final_equity - initial_cash) / initial_cash` |
| CAGR | `(final/initial)^(252/days) - 1` |
| Volatility | std of daily log returns |
| Sharpe Ratio | `mean_log_return / std_log_return * sqrt(252)` |
| Max Drawdown | max peak-to-trough decline in equity curve |
| Win Rate | profitable trades / total trades |
| Profit Factor | gross profit / gross loss |

## Plotting

Single function generating a matplotlib figure with:
- Equity curve (top subplot) with buy/sell markers
- Drawdown curve (bottom subplot)

## Project Layout

```
backtrainer/
  backtrainer/
    __init__.py
    data.py
    strategy.py
    engine.py
    portfolio.py
    metrics.py
    plotting.py
  tests/
    test_data.py
    test_strategy.py
    test_engine.py
    test_portfolio.py
    test_metrics.py
  examples/
    sma_crossover.py
    mean_reversion.py
  pyproject.toml
```

## Dependencies

- `pandas`, `numpy` - core data manipulation
- `yfinance` - Yahoo Finance data source
- `matplotlib` - plotting
- `pytest` - testing

## Testing

- `pytest` as test runner
- Core logic (portfolio, engine, metrics) tested against known scenarios
- Sample DataFrames as test fixtures
- HTTP data fetching tested with recorded/responses fixtures

## Out of Scope (v1)

- Short selling
- Limit/stop orders and partial fills
- Multi-instrument portfolios
- Intraday data
- Live trading integration
- Walk-forward optimization
