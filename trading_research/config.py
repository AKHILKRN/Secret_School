"""Config loading: config.yaml + .env overrides."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


class MarketCfg(BaseModel):
    country: str
    currency: str
    yf_suffix: str = ""
    index_symbol: str
    vix_symbol: str
    sector_index_symbols: dict[str, str] = {}
    universe_file: str
    timezone: str = "UTC"
    fno_expiry_weekday: int = 3
    news_query_suffix: str = "stock"


class LLMCfg(BaseModel):
    provider: str = "anthropic"
    model: str = "claude-sonnet-5-5"
    max_tokens: int = 8000
    temperature: Optional[float] = None
    request_timeout_s: int = 120


class ProvidersCfg(BaseModel):
    prices: str = "yfinance"
    fundamentals: str = "yfinance"
    news: str = "google_rss"
    calendar: str = "yfinance"
    sentiment: str = "yfinance"


class CacheCfg(BaseModel):
    dir: str = ".cache"
    ttl_minutes: int = 60


class PipelineCfg(BaseModel):
    scalp_prefilter: int = 25
    shortlist_size: int = 15
    final_picks: int = 10
    max_debate_rounds: int = Field(2, ge=1, le=2)
    agent_timeout_s: int = 240
    agent_retries: int = 2
    retry_backoff_s: float = 3
    history_days: int = 250
    holding_period_days: int = 7


class PortfolioRules(BaseModel):
    max_single_position_pct: float = 20
    max_sector_pct: float = 40


class Settings(BaseModel):
    market: str
    markets: dict[str, MarketCfg]
    portfolio_file: str = "portfolio.csv"
    sectors: dict[str, str] = {}
    llm: LLMCfg = LLMCfg()
    providers: ProvidersCfg = ProvidersCfg()
    cache: CacheCfg = CacheCfg()
    pipeline: PipelineCfg = PipelineCfg()
    portfolio_rules: PortfolioRules = PortfolioRules()
    runs_dir: str = "runs"
    paper_trade_log: str = "data/paper_trades.jsonl"
    manual_events: list[dict[str, Any]] = []
    schedule: dict[str, Any] = {}
    notify: dict[str, bool] = {}
    root: Path = Path(".")

    @property
    def mkt(self) -> MarketCfg:
        return self.markets[self.market]

    def resolve(self, p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else self.root / path


def load_settings(path: str | Path = "config.yaml", market: str | None = None) -> Settings:
    path = Path(path).resolve()
    load_dotenv(path.parent / ".env")
    raw = yaml.safe_load(path.read_text())
    raw = {k: v for k, v in raw.items() if v is not None}  # empty YAML keys fall back to defaults
    s = Settings(**raw, root=path.parent)
    env = os.environ
    if market:
        s.market = market
    if s.market not in s.markets:
        raise ValueError(f"market {s.market!r} not defined under `markets` in config.yaml")
    if env.get("LLM_MODEL"):
        s.llm.model = env["LLM_MODEL"]
    if env.get("LLM_PROVIDER"):
        s.llm.provider = env["LLM_PROVIDER"]
    for name in ("prices", "fundamentals", "news", "calendar", "sentiment"):
        v = env.get(f"{name.upper().replace('PRICES', 'PRICE')}_PROVIDER")
        if v:
            setattr(s.providers, name, v)
    return s
