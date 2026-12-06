"""Build a Toolbox from config. Add a new provider = write a class + register one line here."""
from __future__ import annotations

from pathlib import Path

from ..cache import Cache
from ..config import Settings
from . import mock, news_rss, yfinance_tools as yft
from .base import Toolbox


def build_toolbox(cfg: Settings, use_mock: bool = False) -> Toolbox:
    if use_mock:
        return Toolbox(mock.MockPrices(), mock.MockFundamentals(), mock.MockNews(),
                       mock.MockCalendar(), mock.MockSentiment(), is_mock=True)
    cache = Cache(cfg.resolve(cfg.cache.dir), cfg.cache.ttl_minutes)
    p = cfg.providers
    registry = {
        "prices": {"yfinance": lambda: yft.YFPrices(cfg, cache), "mock": lambda: mock.MockPrices()},
        "fundamentals": {"yfinance": lambda: yft.YFFundamentals(cfg, cache), "mock": lambda: mock.MockFundamentals()},
        "news": {"google_rss": lambda: news_rss.GoogleRssNews(cfg, cache), "yfinance": lambda: news_rss.YFNews(cfg, cache),
                 "mock": lambda: mock.MockNews()},
        "calendar": {"yfinance": lambda: yft.YFCalendar(cfg, cache), "mock": lambda: mock.MockCalendar()},
        "sentiment": {"yfinance": lambda: yft.YFSentiment(cfg, cache), "mock": lambda: mock.MockSentiment()},
    }
    def pick(kind: str, name: str):
        try:
            return registry[kind][name]()
        except KeyError:
            raise ValueError(f"unknown {kind} provider {name!r}; options: {sorted(registry[kind])}")
    return Toolbox(pick("prices", p.prices), pick("fundamentals", p.fundamentals), pick("news", p.news),
                   pick("calendar", p.calendar), pick("sentiment", p.sentiment))
