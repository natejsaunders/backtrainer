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
        bar = sample_data.iloc[1]
        p.fill_orders(bar)
        expected_shares = int(10000 // 102)
        expected_cash = 10000 - 98 * 102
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
        bar = sample_data.iloc[2]
        p.fill_orders(bar)
        expected_proceeds = 100 * 101
        expected_pnl = 100 * (101 - 50)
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
        bar = sample_data.iloc[2]
        p.fill_orders(bar)
        expected_shares = int(math.ceil(100 * 0.5))
        assert p.shares == 50
        assert p.avg_cost == 50.0
        assert len(p.trades) == 1
        assert p.trades[0].shares == expected_shares

    def test_partial_buy(self, sample_data):
        p = Portfolio(cash=10000)
        p.buy(frac=0.5)
        bar = sample_data.iloc[1]
        p.fill_orders(bar)
        available = 10000 * 0.5
        expected_shares = int(5000 // 102)
        expected_cash = 10000 - 49 * 102
        assert p.shares == expected_shares
        assert p.cash == expected_cash

    def test_avg_cost_after_multiple_buys(self, sample_data):
        p = Portfolio(cash=20000)
        p.buy(frac=1.0)
        p.fill_orders(sample_data.iloc[0])
        assert p.shares == 200
        assert p.avg_cost == 100.0
        assert p.cash == 0

        p.cash = 20000
        p._buy_pending = None
        p.buy(frac=1.0)
        p.fill_orders(sample_data.iloc[1])
        assert p.shares == 396
        expected_avg = (200 * 100 + 196 * 102) / 396
        assert p.avg_cost == pytest.approx(expected_avg)

    def test_record_equity(self, sample_data):
        p = Portfolio(cash=10000)
        p.shares = 50
        p.cash = 5000
        p.record_equity(sample_data.iloc[0])
        expected_equity = 5000 + 50 * 101
        assert p.equity_history == [expected_equity]

    def test_fill_buy_then_sell_full_pnl(self, sample_data):
        p = Portfolio(cash=10000)
        p.buy(frac=1.0)
        p.fill_orders(sample_data.iloc[1])
        assert p.shares == 98
        assert p.cash == 4

        p.sell(frac=1.0)
        p.fill_orders(sample_data.iloc[3])
        expected_pnl = 98 * (103 - 102)
        assert p.cash == 4 + 98 * 103
        assert p.shares == 0
        assert p.trades[1].pnl == expected_pnl

    def test_fill_buy_insufficient_cash(self, sample_data):
        p = Portfolio(cash=1)
        p.buy(frac=1.0)
        p.fill_orders(sample_data.iloc[0])
        assert p.shares == 0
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
        p.fill_orders(sample_data.iloc[0])
        assert p.avg_cost == 100.0
        p.sell(frac=1.0)
        p.fill_orders(sample_data.iloc[1])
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
