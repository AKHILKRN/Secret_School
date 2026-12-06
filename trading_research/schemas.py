"""Pydantic schemas: the contract for every agent's JSON output and the final report.

Rule enforced throughout: missing data is `None` / "unavailable", never invented.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DISCLAIMER = (
    "RESEARCH ONLY — not investment advice. These are model-generated ideas built on "
    "possibly incomplete or delayed data. No orders are placed. Trading, especially "
    "short-selling and scalping, can lose more than you invest. Verify every number "
    "independently and use your own stop-losses and position sizing."
)

Score = Field(ge=0, le=10)


class Strict(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)


class Direction(str, Enum):
    ACCUMULATE = "ACCUMULATE"
    SHORT = "SHORT"


class Bias(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"
    NEUTRAL = "NEUTRAL"


class Source(Strict):
    name: str
    url: Optional[str] = None
    timestamp: Optional[str] = None  # ISO-8601 or "unavailable"


# ---- 1. Scalp selector ---------------------------------------------------
class ScalpCandidate(Strict):
    symbol: str
    setup: str = Field(description="e.g. volume spike, gap-up, range breakout, high ATR")
    reasons: list[str] = Field(min_length=1)
    scalp_score: float = Score
    metrics: dict[str, Optional[float]] = {}  # avg_volume, volume_ratio, atr_pct, gap_pct, spread_pct …


class ScalpShortlist(Strict):
    candidates: list[ScalpCandidate] = Field(min_length=1)
    universe_size: int = Field(ge=0)
    data_gaps: list[str] = []
    sources: list[Source] = []

    @property
    def symbols(self) -> list[str]:
        return [c.symbol for c in self.candidates]


# ---- 2. Fundamentals -----------------------------------------------------
class FundamentalView(Strict):
    symbol: str
    score: Optional[float] = Field(None, ge=0, le=10)  # None => unavailable
    revenue_growth_pct: Optional[float] = None
    profit_growth_pct: Optional[float] = None
    operating_margin_pct: Optional[float] = None
    debt_to_equity: Optional[float] = None
    roe_pct: Optional[float] = None
    roce_pct: Optional[float] = None
    pe: Optional[float] = None
    peer_pe: Optional[float] = None
    promoter_holding_pct: Optional[float] = None
    red_flags: list[str] = []
    summary: str
    unavailable_fields: list[str] = []


class FundamentalReport(Strict):
    views: list[FundamentalView]
    sources: list[Source] = []


# ---- 3. Sentiment --------------------------------------------------------
class MarketMood(str, Enum):
    BULLISH = "BULLISH"
    NEUTRAL = "NEUTRAL"
    BEARISH = "BEARISH"


class StockSentiment(Strict):
    symbol: str
    score: Optional[float] = Field(None, ge=0, le=10)  # 10 = very bullish
    rationale: str


class SentimentReport(Strict):
    market_mood: MarketMood
    market_score: float = Score
    index_trend: str
    vix_level: Optional[float] = None
    vix_comment: str = "unavailable"
    fii_dii: str = "unavailable"
    put_call_ratio: Optional[float] = None
    sector_rotation: str = "unavailable"
    social_analyst_sentiment: str = "unavailable"
    stocks: list[StockSentiment]
    sources: list[Source] = []


# ---- 4. Technical --------------------------------------------------------
class TechnicalView(Strict):
    symbol: str
    score: Optional[float] = Field(None, ge=0, le=10)
    bias: Bias
    last_close: Optional[float] = None
    entry: Optional[float] = None
    stop_loss: Optional[float] = None
    targets: list[float] = []
    support: list[float] = []
    resistance: list[float] = []
    indicators: dict[str, Optional[float]] = {}
    patterns: list[str] = []
    summary: str

    @model_validator(mode="after")
    def _levels_coherent(self):
        if self.bias is Bias.LONG and self.entry and self.stop_loss:
            if self.stop_loss >= self.entry:
                raise ValueError(f"{self.symbol}: LONG stop_loss must be below entry")
            if any(t <= self.entry for t in self.targets):
                raise ValueError(f"{self.symbol}: LONG targets must be above entry")
        if self.bias is Bias.SHORT and self.entry and self.stop_loss:
            if self.stop_loss <= self.entry:
                raise ValueError(f"{self.symbol}: SHORT stop_loss must be above entry")
            if any(t >= self.entry for t in self.targets):
                raise ValueError(f"{self.symbol}: SHORT targets must be below entry")
        return self


class TechnicalReport(Strict):
    views: list[TechnicalView]
    sources: list[Source] = []


# ---- 5. News -------------------------------------------------------------
class Impact(str, Enum):
    POSITIVE = "POSITIVE"
    NEGATIVE = "NEGATIVE"
    NEUTRAL = "NEUTRAL"


class NewsItem(Strict):
    symbol: Optional[str] = None  # None => sector / macro
    scope: Literal["STOCK", "SECTOR", "MACRO", "REGULATORY", "CORPORATE_ACTION"] = "STOCK"
    headline: str
    summary: str
    impact: Impact
    url: str
    published_at: str  # ISO timestamp as given by the source, else "unavailable"


class NewsReport(Strict):
    items: list[NewsItem]
    symbols_without_news: list[str] = []
    sources: list[Source] = []


# ---- 6. Calendar ---------------------------------------------------------
class EventType(str, Enum):
    EARNINGS = "EARNINGS"
    DIVIDEND = "DIVIDEND"
    SPLIT = "SPLIT"
    BOARD_MEETING = "BOARD_MEETING"
    FNO_EXPIRY = "FNO_EXPIRY"
    POLICY = "POLICY"
    OTHER = "OTHER"


class CalendarEvent(Strict):
    date: str  # YYYY-MM-DD
    type: EventType
    description: str
    symbol: Optional[str] = None  # None => market-wide
    relates_to: Literal["CANDIDATE", "PORTFOLIO", "BOTH", "MARKET"] = "MARKET"
    risk_note: Optional[str] = None
    source: Optional[Source] = None


class CalendarReport(Strict):
    events: list[CalendarEvent]
    window_start: str
    window_end: str
    gaps: list[str] = []  # e.g. "earnings dates unavailable for X"


# ---- 7. Trading specialist ----------------------------------------------
class DebateStatement(Strict):
    agent: str
    symbol: str
    stance: Literal["FOR", "AGAINST", "NEUTRAL"]
    argument: str


class Conflict(Strict):
    symbol: str
    issue: str
    resolved: bool
    resolution: str = ""


class DebateRound(Strict):
    round: int = Field(ge=1, le=2)
    statements: list[DebateStatement]
    conflicts: list[Conflict] = []


class FinalPick(Strict):
    rank: int = Field(ge=1)
    symbol: str
    direction: Direction
    entry_low: float = Field(gt=0)
    entry_high: float = Field(gt=0)
    stop_loss: float = Field(gt=0)
    targets: list[float] = Field(min_length=1)
    risk_reward: float = Field(gt=0)
    confidence_pct: float = Field(ge=0, le=100)
    key_reasons: list[str] = Field(min_length=1)
    key_risks: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _coherent(self):
        if self.entry_low > self.entry_high:
            raise ValueError(f"{self.symbol}: entry_low > entry_high")
        mid = (self.entry_low + self.entry_high) / 2
        if self.direction is Direction.ACCUMULATE:
            if self.stop_loss >= self.entry_low:
                raise ValueError(f"{self.symbol}: ACCUMULATE stop_loss must be below entry zone")
            if any(t <= mid for t in self.targets):
                raise ValueError(f"{self.symbol}: ACCUMULATE targets must be above entry")
        else:
            if self.stop_loss <= self.entry_high:
                raise ValueError(f"{self.symbol}: SHORT stop_loss must be above entry zone")
            if any(t >= mid for t in self.targets):
                raise ValueError(f"{self.symbol}: SHORT targets must be below entry")
        return self

    @property
    def entry_mid(self) -> float:
        return (self.entry_low + self.entry_high) / 2

    def computed_risk_reward(self) -> float:
        risk = abs(self.entry_mid - self.stop_loss)
        return round(abs(self.targets[0] - self.entry_mid) / risk, 2) if risk else 0.0


class TradingSpecialistReport(Strict):
    picks: list[FinalPick] = Field(min_length=1, max_length=10)
    debate: list[DebateRound]
    debate_summary: str
    dropped: list[str] = []  # shortlisted symbols excluded, with reasons in debate_summary
    market_view: str = ""

    @field_validator("picks")
    @classmethod
    def _unique(cls, v):
        syms = [p.symbol for p in v]
        if len(set(syms)) != len(syms):
            raise ValueError("duplicate symbols in picks")
        return v


# ---- 8. Portfolio review -------------------------------------------------
class PortfolioActionType(str, Enum):
    HOLD = "HOLD"
    ADD = "ADD"
    REDUCE = "REDUCE"
    EXIT = "EXIT"


class PortfolioAction(Strict):
    symbol: str
    action: PortfolioActionType
    reason: str
    weight_pct: Optional[float] = None
    suggested_qty_change: Optional[int] = None  # +add / -reduce; None if not applicable
    related_events: list[str] = []


class PortfolioReview(Strict):
    actions: list[PortfolioAction]
    sector_exposure_pct: dict[str, float] = {}
    warnings: list[str] = []
    new_ideas_not_held: list[str] = []
    summary: str = ""


# ---- Run bookkeeping / final report -------------------------------------
class AgentStatus(Strict):
    agent: str
    status: Literal["ok", "failed", "skipped", "fallback"]
    attempts: int = 0
    duration_s: float = 0.0
    error: Optional[str] = None


class ScoreRow(Strict):
    symbol: str
    scalp: Optional[float] = None
    fundamental: Optional[float] = None
    sentiment: Optional[float] = None
    technical: Optional[float] = None
    news: str = "unavailable"
    event_flag: str = ""


class ResearchReport(Strict):
    run_id: str
    generated_at: str
    market: str
    mock_data: bool = False
    market_summary: str
    picks: list[FinalPick]
    score_matrix: list[ScoreRow]
    debate_summary: str
    debate: list[DebateRound] = []
    portfolio: Optional[PortfolioReview] = None
    upcoming_events: list[CalendarEvent] = []
    news_highlights: list[NewsItem] = []
    agent_status: list[AgentStatus]
    warnings: list[str] = []
    disclaimer: str = DISCLAIMER


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")
