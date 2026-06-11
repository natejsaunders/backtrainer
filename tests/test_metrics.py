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
        initial = 10000
        final = 11000
        equity = pd.Series([initial, final])
        trades = pd.DataFrame()
        metrics = compute_metrics(equity, trades, initial_cash=initial)
        cagr = (final / initial) ** (252 / 2) - 1
        assert metrics["cagr"] == pytest.approx(cagr)

    def test_sharpe_ratio_positive(self):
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
        trades = pd.DataFrame({"pnl": [100.0, 50.0, 25.0]})
        metrics = compute_metrics(equity, trades, initial_cash=10000)
        assert metrics["win_rate"] == 1.0

    def test_win_rate_mixed(self):
        equity = pd.Series([10000, 10000])
        trades = pd.DataFrame({"pnl": [100.0, -50.0, 25.0, -10.0]})
        metrics = compute_metrics(equity, trades, initial_cash=10000)
        assert metrics["win_rate"] == 0.5

    def test_win_rate_no_trades(self):
        equity = pd.Series([10000, 10000])
        trades = pd.DataFrame()
        metrics = compute_metrics(equity, trades, initial_cash=10000)
        assert metrics["win_rate"] == 0.0

    def test_profit_factor(self):
        equity = pd.Series([10000, 10000])
        trades = pd.DataFrame({"pnl": [100.0, 50.0, -30.0, -20.0]})
        metrics = compute_metrics(equity, trades, initial_cash=10000)
        assert metrics["profit_factor"] == pytest.approx(150.0 / 50.0)

    def test_profit_factor_no_losing_trades(self):
        equity = pd.Series([10000, 10000])
        trades = pd.DataFrame({"pnl": [100.0, 50.0]})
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
