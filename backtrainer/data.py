from __future__ import annotations

import pandas as pd
import yfinance as yf


class DataLoader:
    REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]

    @classmethod
    def fetch(
        cls,
        symbol: str,
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        ticker = yf.Ticker(symbol)
        history = ticker.history(start=start, end=end)

        if history.empty:
            return pd.DataFrame()

        result = pd.DataFrame()
        for col in cls.REQUIRED_COLUMNS:
            if col in history.columns:
                result[col] = history[col].astype(float)
            else:
                result[col] = 0.0

        result.index.name = "Date"
        return result
