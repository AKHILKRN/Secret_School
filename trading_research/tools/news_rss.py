"""News providers: Google News RSS (no key) and yfinance news. Headlines only — no scraping of article bodies."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus

import requests

from ..cache import Cache
from ..config import Settings
from .base import NewsProvider, ToolResult
from .yfinance_tools import _ok_result, _yf


def parse_rss(xml_text: str, days: int, limit: int = 8) -> list[dict]:
    root = ET.fromstring(xml_text)
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    items = []
    for it in root.iter("item"):
        try:
            ts = parsedate_to_datetime(it.findtext("pubDate", ""))
        except (TypeError, ValueError):
            continue  # no trustworthy timestamp -> skip rather than guess
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        if ts < cutoff:
            continue
        src = it.find("source")
        items.append({"headline": it.findtext("title", "").strip(), "summary": "",
                      "url": it.findtext("link", "").strip(), "published_at": ts.isoformat(timespec="minutes"),
                      "publisher": src.text if src is not None else "Google News"})
        if len(items) >= limit:
            break
    return items


class GoogleRssNews(NewsProvider):
    def __init__(self, cfg: Settings, cache: Cache):
        self.cfg, self.cache = cfg, cache

    def search(self, symbol: str, days: int = 7) -> ToolResult:
        q = quote_plus(f"{symbol} {self.cfg.mkt.news_query_suffix} when:{days}d")
        url = f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"

        def fetch() -> ToolResult:
            try:
                r = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0 research-bot"})
                r.raise_for_status()
                items = parse_rss(r.text, days)
            except Exception as e:
                return ToolResult.unavailable("Google News RSS", f"fetch error: {e}")
            if not items:
                return ToolResult.unavailable("Google News RSS", "no recent items")
            return ToolResult.ok(items, "Google News RSS", url=url)
        return self.cache.get_or_set(f"news:rss:{symbol}:{days}", fetch, _ok_result)


class YFNews(NewsProvider):
    def __init__(self, cfg: Settings, cache: Cache):
        self.cfg, self.cache = cfg, cache

    def search(self, symbol: str, days: int = 7) -> ToolResult:
        def fetch() -> ToolResult:
            try:
                raw = _yf().Ticker(symbol + self.cfg.mkt.yf_suffix).news or []
            except Exception as e:
                return ToolResult.unavailable("Yahoo Finance news", f"fetch error: {e}")
            items = []
            for n in raw:
                c = n.get("content", n)  # newer yfinance nests under "content"
                url = (c.get("canonicalUrl") or {}).get("url") or c.get("link")
                ts = c.get("pubDate") or c.get("providerPublishTime")
                if isinstance(ts, (int, float)):
                    ts = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="minutes")
                if not (c.get("title") and url and ts):
                    continue
                items.append({"headline": c["title"], "summary": c.get("summary", "") or "", "url": url,
                              "published_at": ts, "publisher": (c.get("provider") or {}).get("displayName", "Yahoo Finance")})
            return ToolResult.ok(items[:8], "Yahoo Finance news") if items else ToolResult.unavailable("Yahoo Finance news", "no items")
        return self.cache.get_or_set(f"news:yf:{symbol}", fetch, _ok_result)
