import pytest
import pandas as pd
import matplotlib
matplotlib.use("Agg")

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
