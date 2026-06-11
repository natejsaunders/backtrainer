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
