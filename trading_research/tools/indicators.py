"""Pure-pandas technical indicators. Input: DataFrame with Open/High/Low/Close/Volume."""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def _f(x) -> Optional[float]:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(x) or np.isinf(x) else round(x, 4)


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(loss != 0, 100.0)


def macd(close: pd.Series, fast=12, slow=26, signal=9):
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["Close"].shift()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def rolling_vwap(df: pd.DataFrame, n: int = 20) -> pd.Series:
    """Daily-bar approximation: N-day volume-weighted typical price (NOT intraday session VWAP)."""
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    return (tp * df["Volume"]).rolling(n).sum() / df["Volume"].rolling(n).sum()


def support_resistance(df: pd.DataFrame, lookback: int = 60, k: int = 3) -> tuple[list[float], list[float]]:
    """Swing lows/highs (local extrema over +-k bars) in the last `lookback` bars, nearest first."""
    d = df.tail(lookback)
    last = d["Close"].iloc[-1]
    lows, highs = [], []
    for i in range(k, len(d) - k):
        win_l, win_h = d["Low"].iloc[i - k:i + k + 1], d["High"].iloc[i - k:i + k + 1]
        if d["Low"].iloc[i] == win_l.min():
            lows.append(float(d["Low"].iloc[i]))
        if d["High"].iloc[i] == win_h.max():
            highs.append(float(d["High"].iloc[i]))
    sup = sorted({round(x, 2) for x in lows if x < last}, key=lambda x: last - x)[:3]
    res = sorted({round(x, 2) for x in highs if x > last}, key=lambda x: x - last)[:3]
    return sup, res


def summarize(df: pd.DataFrame) -> dict[str, Optional[float]]:
    """All indicators at the latest bar, as plain floats (None if not computable)."""
    c = df["Close"]
    line, sig, hist = macd(c)
    avg_vol20 = df["Volume"].tail(20).mean()
    prev_close = c.iloc[-2] if len(c) > 1 else np.nan
    return {
        "last_close": _f(c.iloc[-1]),
        "prev_close": _f(prev_close),
        "gap_pct": _f((df["Open"].iloc[-1] / prev_close - 1) * 100) if len(c) > 1 else None,
        "day_change_pct": _f((c.iloc[-1] / prev_close - 1) * 100) if len(c) > 1 else None,
        "sma20": _f(sma(c, 20).iloc[-1]),
        "sma50": _f(sma(c, 50).iloc[-1]),
        "sma200": _f(sma(c, 200).iloc[-1]),
        "ema9": _f(ema(c, 9).iloc[-1]),
        "rsi14": _f(rsi(c).iloc[-1]),
        "macd": _f(line.iloc[-1]),
        "macd_signal": _f(sig.iloc[-1]),
        "macd_hist": _f(hist.iloc[-1]),
        "atr14": _f(atr(df).iloc[-1]),
        "atr_pct": _f(atr(df).iloc[-1] / c.iloc[-1] * 100),
        "vwap20": _f(rolling_vwap(df).iloc[-1]),
        "avg_volume20": _f(avg_vol20),
        "volume_ratio": _f(df["Volume"].iloc[-1] / avg_vol20) if avg_vol20 else None,
        "range_pct": _f((df["High"].iloc[-1] - df["Low"].iloc[-1]) / c.iloc[-1] * 100),
        "high_52w": _f(df["High"].tail(250).max()),
        "low_52w": _f(df["Low"].tail(250).min()),
        "turnover20": _f(avg_vol20 * c.tail(20).mean()) if avg_vol20 else None,
    }
