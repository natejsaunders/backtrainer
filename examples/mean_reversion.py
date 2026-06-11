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
