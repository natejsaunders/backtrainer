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
        assert len(strategy.data) == 3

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
