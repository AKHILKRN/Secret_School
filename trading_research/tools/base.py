"""Provider interfaces. Every data source implements one of these so it can be swapped via config."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Optional

from ..schemas import Source, now_iso


@dataclass
class ToolResult:
    """Uniform wrapper: data + provenance. `available=False` means 'do not invent anything'."""
    data: Any = None
    source: Source = field(default_factory=lambda: Source(name="unknown"))
    available: bool = True
    note: str = ""

    @classmethod
    def ok(cls, data: Any, source: str, url: Optional[str] = None, note: str = "") -> "ToolResult":
        return cls(data, Source(name=source, url=url, timestamp=now_iso()), True, note)

    @classmethod
    def unavailable(cls, source: str, reason: str) -> "ToolResult":
        return cls(None, Source(name=source, timestamp=now_iso()), False, reason)

    def to_payload(self) -> dict:
        """JSON-able view handed to LLM agents."""
        if not self.available:
            return {"status": "unavailable", "reason": self.note, "source": self.source.name}
        return {"status": "ok", "source": self.source.model_dump(), "data": self.data}


class PriceProvider(ABC):
    name = "prices"

    @abstractmethod
    def universe(self) -> list[str]: ...

    @abstractmethod
    def history(self, symbol: str, days: int) -> ToolResult:
        """data: DataFrame indexed by date with Open/High/Low/Close/Volume."""

    @abstractmethod
    def quote(self, symbol: str) -> ToolResult:
        """data: dict with optional bid, ask, last."""


class FundamentalsProvider(ABC):
    name = "fundamentals"

    @abstractmethod
    def get(self, symbol: str) -> ToolResult:
        """data: dict of raw metrics (None where unknown)."""


class NewsProvider(ABC):
    name = "news"

    @abstractmethod
    def search(self, symbol: str, days: int = 7) -> ToolResult:
        """data: list of {headline, summary, url, published_at, publisher}."""


class CalendarProvider(ABC):
    name = "calendar"

    @abstractmethod
    def events(self, symbols: list[str], start: date, end: date) -> ToolResult:
        """data: list of {date, type, description, symbol, source}."""


class SentimentProvider(ABC):
    name = "sentiment"

    @abstractmethod
    def market_snapshot(self) -> ToolResult:
        """data: {index, vix, sectors, fii_dii, put_call_ratio} (None for unavailable pieces)."""


@dataclass
class Toolbox:
    prices: PriceProvider
    fundamentals: FundamentalsProvider
    news: NewsProvider
    calendar: CalendarProvider
    sentiment: SentimentProvider
    is_mock: bool = False
