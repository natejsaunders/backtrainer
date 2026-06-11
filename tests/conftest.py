import pytest
import pandas as pd
import numpy as np


@pytest.fixture
def sample_data():
    dates = pd.date_range("2023-01-02", "2023-01-11", freq="D")
    data = pd.DataFrame({
        "Open":   [100.0, 102.0, 101.0, 103.0, 105.0, 104.0, 106.0, 108.0, 107.0, 109.0],
        "High":   [101.0, 103.0, 102.0, 104.0, 106.0, 105.0, 107.0, 109.0, 108.0, 110.0],
        "Low":    [99.0,  101.0, 100.0, 102.0, 104.0, 103.0, 105.0, 107.0, 106.0, 108.0],
        "Close":  [101.0, 102.0, 102.0, 104.0, 105.0, 105.0, 107.0, 108.0, 108.0, 109.0],
        "Volume": [1000] * 10,
    }, index=dates)
    data.index.name = "Date"
    return data
