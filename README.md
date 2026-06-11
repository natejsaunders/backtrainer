# Backtrainer

A Python framework for backtesting single-stock trading strategies with daily Yahoo Finance data.

## Quick Start

```python
from backtrainer import DataLoader, Strategy, Backtest, plot_equity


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


data = DataLoader.fetch("AAPL", start="2020-01-01", end="2023-12-31")
result = Backtest(SmaCrossover, data, cash=10000).run()

print(result.metrics)
plot_equity(result.equity, result.trades)
```

## Installation

```bash
pip install backtrainer
```

Or from source:

```bash
git clone <repo>
cd backtrainer
pip install -e ".[dev]"
```

## API

### Strategy

Create a subclass with two methods:

- `init()` — called once before the backtest runs. Use it to precompute indicators on `self.data`, the full DataFrame.
- `next()` — called once per bar. Use `self.data` (sliced up to the current bar) and call `self.buy()` or `self.sell()`.

```python
class MyStrategy(Strategy):
    def init(self):
        self.data["sma"] = self.data["Close"].rolling(20).mean()

    def next(self):
        if self.position == 0 and self.data.Close.iloc[-1] > self.data.sma.iloc[-1]:
            self.buy()
```

**Available in `next()`:**
- `self.position` — int, current shares held
- `self.equity` — float, current portfolio value
- `self.data` — DataFrame sliced up to current bar
- `self.buy(frac=1.0)` — place a buy order for `frac` of available cash
- `self.sell(frac=1.0)` — place a sell order for `frac` of held shares

Orders fill at the **next bar's Open** price. Only long positions, market orders only.

### Backtest

```python
result = Backtest(MyStrategy, data, cash=10000).run()
```

Returns a `BacktestResult` with:
- `result.equity` — pandas Series of daily portfolio value
- `result.trades` — DataFrame of individual trades (date, side, price, shares, pnl)
- `result.metrics` — dict of performance statistics

### Metrics

| Metric | Description |
|--------|-------------|
| `total_return` | `(final - initial) / initial` |
| `cagr` | Annualized return (252 trading days) |
| `volatility` | Standard deviation of daily log returns |
| `sharpe_ratio` | Risk-adjusted return (log returns, 252 annualization) |
| `max_drawdown` | Maximum peak-to-trough decline |
| `win_rate` | Profitable trades / total trades |
| `profit_factor` | Gross profit / gross loss |

### Plotting

```python
from backtrainer import plot_equity
fig = plot_equity(result.equity, result.trades)
fig.savefig("result.png")
```

Generates a matplotlib figure with an equity curve (top, with buy/sell markers) and drawdown (bottom).

### Data Loader

```python
data = DataLoader.fetch("AAPL", start="2020-01-01", end="2023-12-31")
# Returns DataFrame with columns: Open, High, Low, Close, Volume
```

## Examples

See `examples/`:
- `sma_crossover.py` — buy when close > SMA20, sell when close < SMA50
- `mean_reversion.py` — buy when RSI < 30, sell when RSI > 70

## Development

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

## Limitations (v1)

- Long-only strategies only
- Market orders only (no limit/stop)
- Single instrument per backtest
- Daily bar data only
- No commission or slippage model
