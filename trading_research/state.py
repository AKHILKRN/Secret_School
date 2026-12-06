"""Shared run state passed between agents + portfolio loading."""
from __future__ import annotations

import csv
import threading
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from pydantic import BaseModel, Field

from .config import Settings
from .schemas import (AgentStatus, CalendarReport, FundamentalReport, NewsReport, PortfolioReview,
                      ScalpShortlist, SentimentReport, TechnicalReport, TradingSpecialistReport)


class Holding(BaseModel):
    symbol: str
    qty: int = Field(gt=0)
    avg_price: float = Field(gt=0)


def load_portfolio(path: Path) -> tuple[list[Holding], list[str]]:
    """Returns (holdings, warnings). Bad rows are skipped and reported, never silently fixed."""
    if not path.exists():
        return [], [f"portfolio file {path} not found — portfolio review will be skipped"]
    holdings, warns = [], []
    with path.open(newline="") as f:
        for i, row in enumerate(csv.DictReader(f), start=2):
            try:
                holdings.append(Holding(symbol=row["symbol"].strip().upper(), qty=int(float(row["qty"])),
                                        avg_price=float(row["avg_price"])))
            except Exception as e:
                warns.append(f"portfolio.csv line {i} skipped: {e}")
    return holdings, warns


@dataclass
class RunState:
    cfg: Settings
    run_id: str
    as_of: date
    holdings: list[Holding] = field(default_factory=list)
    # agent outputs (None => agent failed / skipped)
    shortlist: Optional[ScalpShortlist] = None
    fundamental: Optional[FundamentalReport] = None
    sentiment: Optional[SentimentReport] = None
    technical: Optional[TechnicalReport] = None
    news: Optional[NewsReport] = None
    calendar: Optional[CalendarReport] = None
    specialist: Optional[TradingSpecialistReport] = None
    portfolio_review: Optional[PortfolioReview] = None
    # shared scratch
    history: dict[str, pd.DataFrame] = field(default_factory=dict)
    statuses: list[AgentStatus] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def warn(self, msg: str) -> None:
        with self._lock:
            self.warnings.append(msg)

    @property
    def shortlist_symbols(self) -> list[str]:
        return self.shortlist.symbols if self.shortlist else []

    @property
    def holding_symbols(self) -> list[str]:
        return [h.symbol for h in self.holdings]

    def last_close(self, symbol: str) -> Optional[float]:
        df = self.history.get(symbol)
        return float(df["Close"].iloc[-1]) if df is not None and len(df) else None
