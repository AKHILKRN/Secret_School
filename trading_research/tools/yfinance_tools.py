"""yfinance-backed providers (free, delayed, unofficial — good enough for research, verify before acting)."""
from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Optional

import pandas as pd

from ..cache import Cache
from ..config import Settings
from .base import (CalendarProvider, FundamentalsProvider, PriceProvider, SentimentProvider,
                   ToolResult)

SRC = "Yahoo Finance via yfinance"


def _yf():
    try:
        import yfinance as yf
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("yfinance not installed: pip install -r requirements.txt") from e
    return yf


def _ok_result(r: ToolResult) -> bool:
    return r.available


class _Base:
    def __init__(self, cfg: Settings, cache: Cache):
        self.cfg, self.cache = cfg, cache

    def yf_symbol(self, s: str) -> str:
        return s + self.cfg.mkt.yf_suffix


class YFPrices(_Base, PriceProvider):
    def universe(self) -> list[str]:
        p = self.cfg.resolve(self.cfg.mkt.universe_file)
        return [l.strip() for l in p.read_text().splitlines() if l.strip() and not l.startswith("#")]

    def history(self, symbol: str, days: int) -> ToolResult:
        def fetch() -> ToolResult:
            try:
                df = _yf().Ticker(self.yf_symbol(symbol)).history(period=f"{max(days, 30) * 2}d", auto_adjust=False)
            except Exception as e:
                return ToolResult.unavailable(SRC, f"fetch error: {e}")
            if df is None or df.empty:
                return ToolResult.unavailable(SRC, "no price data returned")
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().tail(days)
            df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
            return ToolResult.ok(df, SRC, url=f"https://finance.yahoo.com/quote/{self.yf_symbol(symbol)}")
        return self.cache.get_or_set(f"hist:{self.cfg.market}:{symbol}:{days}", fetch, _ok_result)

    def quote(self, symbol: str) -> ToolResult:
        def fetch() -> ToolResult:
            try:
                info = _yf().Ticker(self.yf_symbol(symbol)).info
            except Exception as e:
                return ToolResult.unavailable(SRC, f"fetch error: {e}")
            bid, ask = info.get("bid"), info.get("ask")
            if not bid or not ask:  # Yahoo often returns 0/None outside market hours
                return ToolResult.unavailable(SRC, "bid/ask not provided")
            return ToolResult.ok({"bid": bid, "ask": ask, "spread_pct": round((ask - bid) / ((ask + bid) / 2) * 100, 4)}, SRC)
        return self.cache.get_or_set(f"quote:{self.cfg.market}:{symbol}", fetch, _ok_result)


def _pct(x: Optional[float]) -> Optional[float]:
    return None if x is None else round(float(x) * 100, 2)


class YFFundamentals(_Base, FundamentalsProvider):
    def get(self, symbol: str) -> ToolResult:
        def fetch() -> ToolResult:
            try:
                i = _yf().Ticker(self.yf_symbol(symbol)).info
            except Exception as e:
                return ToolResult.unavailable(SRC, f"fetch error: {e}")
            if not i or len(i) < 5:
                return ToolResult.unavailable(SRC, "no fundamentals returned")
            de = i.get("debtToEquity")
            data = {
                "revenue_growth_pct": _pct(i.get("revenueGrowth")),
                "profit_growth_pct": _pct(i.get("earningsGrowth")),
                "operating_margin_pct": _pct(i.get("operatingMargins")),
                "debt_to_equity": None if de is None else round(de / 100, 2),  # Yahoo reports in %
                "roe_pct": _pct(i.get("returnOnEquity")),
                "roce_pct": None,  # not provided by Yahoo
                "pe": i.get("trailingPE"),
                "peer_pe": None,  # not provided; plug a screener provider here
                "promoter_holding_pct": _pct(i.get("heldPercentInsiders")),  # insider holding proxy
                "sector": i.get("sector"),
                "industry": i.get("industry"),
                "market_cap": i.get("marketCap"),
            }
            return ToolResult.ok(data, SRC, note="promoter_holding_pct is Yahoo 'insider holding' (proxy)")
        return self.cache.get_or_set(f"fund:{self.cfg.market}:{symbol}", fetch, _ok_result)


class YFCalendar(_Base, CalendarProvider):
    def events(self, symbols: list[str], start: date, end: date) -> ToolResult:
        yf = _yf()
        out: list[dict] = []
        for s in symbols:
            def fetch(s=s) -> ToolResult:
                try:
                    cal = yf.Ticker(self.yf_symbol(s)).calendar
                except Exception as e:
                    return ToolResult.unavailable(SRC, f"{s}: {e}")
                return ToolResult.ok(cal if isinstance(cal, dict) else {}, SRC)
            r = self.cache.get_or_set(f"cal:{self.cfg.market}:{s}", fetch, _ok_result)
            if not r.available:
                continue
            for key, etype in (("Earnings Date", "EARNINGS"), ("Ex-Dividend Date", "DIVIDEND"), ("Dividend Date", "DIVIDEND")):
                v = r.data.get(key)
                vals = v if isinstance(v, (list, tuple)) else [v]
                for d in vals:
                    if isinstance(d, datetime):
                        d = d.date()
                    if isinstance(d, date) and start <= d <= end:
                        out.append({"date": d.isoformat(), "type": etype, "symbol": s,
                                    "description": f"{s}: {key}", "source": SRC})
        return ToolResult.ok(out, SRC, note="splits/board meetings not provided by Yahoo; add via manual_events")


class YFSentiment(_Base, SentimentProvider):
    def _series(self, sym: str) -> Optional[pd.DataFrame]:
        try:
            df = _yf().Ticker(sym).history(period="1y")
            return df if df is not None and not df.empty else None
        except Exception:
            return None

    def market_snapshot(self) -> ToolResult:
        def fetch() -> ToolResult:
            m = self.cfg.mkt
            idx, vix = self._series(m.index_symbol), self._series(m.vix_symbol)
            if idx is None:
                return ToolResult.unavailable(SRC, f"index {m.index_symbol} unavailable")
            c = idx["Close"]
            data = {
                "index": {"symbol": m.index_symbol, "last": round(float(c.iloc[-1]), 2),
                          "ret_5d_pct": round(float(c.iloc[-1] / c.iloc[-6] - 1) * 100, 2) if len(c) > 6 else None,
                          "ret_20d_pct": round(float(c.iloc[-1] / c.iloc[-21] - 1) * 100, 2) if len(c) > 21 else None,
                          "above_sma50": bool(c.iloc[-1] > c.tail(50).mean()) if len(c) >= 50 else None,
                          "above_sma200": bool(c.iloc[-1] > c.tail(200).mean()) if len(c) >= 200 else None},
                "vix": None if vix is None else {"last": round(float(vix["Close"].iloc[-1]), 2),
                                                 "change_5d_pct": round(float(vix["Close"].iloc[-1] / vix["Close"].iloc[-6] - 1) * 100, 2) if len(vix) > 6 else None},
                "sectors": {},
                "fii_dii": None,          # no free reliable API; plug a provider (NSE/Trendlyne) to fill
                "put_call_ratio": None,   # idem (NSE option chain)
            }
            for name, sym in m.sector_index_symbols.items():
                s = self._series(sym)
                if s is not None and len(s) > 6:
                    data["sectors"][name] = round(float(s["Close"].iloc[-1] / s["Close"].iloc[-6] - 1) * 100, 2)
            return ToolResult.ok(data, SRC)
        return self.cache.get_or_set(f"sent:{self.cfg.market}", fetch, _ok_result)
