"""SMA crossover strategy: buy when close crosses above SMA20, sell when below SMA50."""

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
