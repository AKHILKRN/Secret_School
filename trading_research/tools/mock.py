"""Synthetic providers for the offline dry run. ALL output is fake and labelled MOCK."""
from __future__ import annotations

import zlib
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from ..schemas import now_iso
from .base import (CalendarProvider, FundamentalsProvider, NewsProvider, PriceProvider,
                   SentimentProvider, ToolResult)

SRC = "MOCK DATA (synthetic — not real market data)"
MOCK_UNIVERSE = ["RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "SBIN", "ITC", "LT", "AXISBANK",
                 "BAJFINANCE", "MARUTI", "SUNPHARMA", "TATASTEEL", "NTPC", "ONGC", "TITAN", "WIPRO",
                 "HINDALCO", "CIPLA", "M&M", "COALINDIA", "TATAMOTORS", "ADANIPORTS", "HCLTECH"]


def _rng(symbol: str, salt: str = "") -> np.random.RandomState:
    return np.random.RandomState(zlib.crc32((symbol + salt).encode()) % (2**32))


def _last_weekday(d: date) -> date:
    while d.weekday() > 4:
        d -= timedelta(days=1)
    return d


class MockPrices(PriceProvider):
    def __init__(self, universe: list[str] | None = None):
        self._universe = universe or MOCK_UNIVERSE

    def universe(self) -> list[str]:
        return list(self._universe)

    def history(self, symbol: str, days: int) -> ToolResult:
        r = _rng(symbol)
        n = max(days, 60)
        base = 100 + r.rand() * 3000
        drift = r.uniform(-0.0004, 0.0012)
        vol = r.uniform(0.008, 0.025)
        close = base * np.exp(np.cumsum(r.normal(drift, vol, n)))
        open_ = close * (1 + r.normal(0, vol / 3, n))
        high = np.maximum(open_, close) * (1 + np.abs(r.normal(0, vol / 2, n)))
        low = np.minimum(open_, close) * (1 - np.abs(r.normal(0, vol / 2, n)))
        volume = r.uniform(0.5e6, 8e6, n) * (1 + 2.5 * (r.rand(n) > 0.95))
        volume[-1] *= r.choice([0.8, 1.0, 2.2, 3.0])  # some symbols show a latest-day spike
        end = _last_weekday(date.today())
        idx = pd.bdate_range(end=end, periods=n)
        df = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume}, index=idx)
        return ToolResult.ok(df, SRC)

    def quote(self, symbol: str) -> ToolResult:
        return ToolResult.unavailable(SRC, "bid/ask not simulated")


class MockFundamentals(FundamentalsProvider):
    def get(self, symbol: str) -> ToolResult:
        r = _rng(symbol, "f")
        d = {
            "revenue_growth_pct": round(r.uniform(-5, 25), 1),
            "profit_growth_pct": round(r.uniform(-15, 35), 1),
            "operating_margin_pct": round(r.uniform(8, 35), 1),
            "debt_to_equity": round(r.uniform(0.0, 2.2), 2),
            "roe_pct": round(r.uniform(6, 28), 1),
            "roce_pct": None,  # deliberately unavailable to exercise gap handling
            "pe": round(r.uniform(10, 45), 1),
            "peer_pe": round(r.uniform(15, 35), 1),
            "promoter_holding_pct": round(r.uniform(0, 70), 1) if r.rand() > 0.2 else None,
            "sector": None,
        }
        return ToolResult.ok(d, SRC)


class MockNews(NewsProvider):
    def search(self, symbol: str, days: int = 7) -> ToolResult:
        r = _rng(symbol, "n")
        if r.rand() < 0.15:
            return ToolResult.unavailable(SRC, "no mock news for this symbol")
        now = datetime.now().astimezone()
        items = []
        for i in range(r.randint(1, 4)):
            tone = r.choice(["beats estimates", "faces regulatory query", "announces capacity expansion",
                             "sees analyst target change", "reports muted order inflow"])
            items.append({
                "headline": f"[MOCK] {symbol} {tone}",
                "summary": f"Synthetic headline #{i + 1} generated for dry-run testing only.",
                "url": f"https://example.invalid/mock-news/{symbol}/{i + 1}",
                "published_at": (now - timedelta(hours=int(r.randint(2, 24 * days)))).isoformat(timespec="minutes"),
                "publisher": "MockWire",
            })
        return ToolResult.ok(items, SRC)


class MockCalendar(CalendarProvider):
    def events(self, symbols: list[str], start: date, end: date) -> ToolResult:
        out = []
        span = max((end - start).days, 1)
        for s in symbols:
            r = _rng(s, "c")
            if r.rand() < 0.2:
                d = start + timedelta(days=int(r.randint(0, span + 1)))
                kind = r.choice(["EARNINGS", "DIVIDEND", "BOARD_MEETING"])
                out.append({"date": d.isoformat(), "type": kind, "symbol": s,
                            "description": f"[MOCK] {s} {kind.lower().replace('_', ' ')}", "source": SRC})
        return ToolResult.ok(out, SRC)


class MockSentiment(SentimentProvider):
    def market_snapshot(self) -> ToolResult:
        return ToolResult.ok({
            "index": {"symbol": "MOCKIDX", "last": 24500.0, "ret_5d_pct": 0.8, "ret_20d_pct": 2.1,
                      "above_sma50": True, "above_sma200": True},
            "vix": {"last": 13.6, "change_5d_pct": -4.2},
            "sectors": {"Bank": 1.2, "IT": -0.4, "Auto": 0.9, "Pharma": 0.1, "FMCG": -0.2, "Metal": 1.8},
            "fii_dii": None, "put_call_ratio": None,
        }, SRC)
