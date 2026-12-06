import numpy as np
import pandas as pd

from trading_research.tools import indicators as ind


def frame(n=120, trend=0.5):
    close = 100 + np.arange(n) * trend + np.sin(np.arange(n) / 3)
    return pd.DataFrame({"Open": close - 0.2, "High": close + 1, "Low": close - 1, "Close": close,
                         "Volume": np.full(n, 1000.0)}, index=pd.bdate_range("2026-01-01", periods=n))


def test_rsi_bounds_and_direction():
    up, down = ind.rsi(frame(trend=1)["Close"]).iloc[-1], ind.rsi(frame(trend=-1)["Close"]).iloc[-1]
    assert 0 <= down < 50 < up <= 100


def test_atr_positive_and_summary_complete():
    s = ind.summarize(frame())
    assert s["atr14"] > 0 and s["sma50"] and s["sma200"] is None  # 120 bars -> no SMA200
    assert s["volume_ratio"] == 1.0


def test_support_resistance_sides():
    df = frame(trend=0.0)
    sup, res = ind.support_resistance(df)
    last = df["Close"].iloc[-1]
    assert all(x < last for x in sup) and all(x > last for x in res)
