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
        # Bar 0: no fill yet, equity = 10000 (all cash)
        assert result.equity.iloc[0] == 10000
        # Fill happens at bar 1 Open=102
        first_trade = result.trades.iloc[0]
        expected_shares = first_trade["shares"]
        cash_left = 10000 - expected_shares * 102.0
        for i in range(1, len(sample_data)):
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
