"""Agent 3 — Market Sentiment Analyst."""
from __future__ import annotations

from ..schemas import SentimentReport, Source
from ..state import RunState
from ..tools import indicators as ind
from .base import Agent


class SentimentAnalyst(Agent):
    name = "sentiment"
    tool_names = ["sentiment.market_snapshot", "prices.history"]
    output_model = SentimentReport
    system_prompt = """ROLE: Market Sentiment Analyst.
Judge the overall market mood (BULLISH / NEUTRAL / BEARISH, market_score 0-10 where 10 = very bullish) from:
index trend (returns, position vs 50/200-day average), volatility index level and change, FII/DII flows,
put-call ratio, sector rotation (which sectors lead/lag over 5 days), and social/analyst sentiment.
Pieces that are null/unavailable in the input MUST be reported as "unavailable" — never estimate FII/DII,
PCR or social sentiment from memory. Then score each shortlisted stock 0-10 (10 = very bullish sentiment)
using its relative strength, momentum, sector tailwind/headwind and the market mood. Give a one-line rationale each."""

    def prepare(self, state: RunState) -> dict:
        snap = self.tools.sentiment.market_snapshot()
        stocks = {}
        for s in state.shortlist_symbols:
            df = self.history(state, s)
            if df is None:
                stocks[s] = None
                continue
            m = ind.summarize(df)
            c = df["Close"]
            stocks[s] = {"ret_5d_pct": round(float(c.iloc[-1] / c.iloc[-6] - 1) * 100, 2) if len(c) > 6 else None,
                         "ret_20d_pct": round(float(c.iloc[-1] / c.iloc[-21] - 1) * 100, 2) if len(c) > 21 else None,
                         "rsi14": m["rsi14"], "volume_ratio": m["volume_ratio"],
                         "sector": state.cfg.sectors.get(s, "Unclassified")}
        return {"as_of": state.as_of.isoformat(), "market_snapshot": snap.to_payload(), "stocks": stocks}

    def post_process(self, out: SentimentReport, state, payload):
        snap = payload["market_snapshot"]
        data = snap.get("data") or {}
        # ground the raw indicators in tool data
        vix = data.get("vix")
        out.vix_level = vix["last"] if vix else None
        if not vix:
            out.vix_comment = "unavailable"
        if not data.get("fii_dii"):
            out.fii_dii = "unavailable"
        out.put_call_ratio = data.get("put_call_ratio")
        if not data.get("sectors"):
            out.sector_rotation = "unavailable"
        out.stocks = [s for s in out.stocks if s.symbol in payload["stocks"]]
        for s in out.stocks:
            if payload["stocks"][s.symbol] is None:
                s.score = None
        out.sources = [Source(**snap["source"])] if snap["status"] == "ok" else [Source(name="market snapshot unavailable")]
        return out
