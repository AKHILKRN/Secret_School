"""Agent 4 — Technical Analyst."""
from __future__ import annotations

from ..schemas import Bias, Source, TechnicalReport
from ..state import RunState
from ..tools import indicators as ind
from .base import Agent


class TechnicalAnalyst(Agent):
    name = "technical"
    tool_names = ["prices.history", "indicators"]
    output_model = TechnicalReport
    system_prompt = """ROLE: Technical Analyst.
For each stock use the supplied indicators (trend via SMA/EMA, RSI, MACD, ATR, 20-day volume-weighted price
'vwap20' — a daily-bar approximation, NOT an intraday VWAP — volume ratio) and swing support/resistance to
set: bias (LONG / SHORT / NEUTRAL), a score 0-10 (10 = cleanest setup in the bias direction), chart patterns you can
justify from the data (flag any as tentative), an entry price, a stop-loss and 1-3 targets.
Rules: levels must be near `last_close` (entry within 5%); stop-loss placed beyond a support/resistance level or
~1-1.5x ATR; LONG: stop < entry < targets; SHORT: targets < entry < stop; aim for reward/risk >= 1.5, else bias NEUTRAL
with null levels. Copy indicator values from the input."""

    def prepare(self, state: RunState) -> dict:
        stocks = {}
        for s in state.shortlist_symbols:
            df = self.history(state, s)
            if df is None:
                stocks[s] = None
                continue
            sup, res = ind.support_resistance(df)
            stocks[s] = {"indicators": ind.summarize(df), "support": sup, "resistance": res,
                         "last_5_bars": [{"date": str(i.date()), **{k: round(float(r[k]), 2) for k in ("Open", "High", "Low", "Close")},
                                          "Volume": int(r["Volume"])} for i, r in df.tail(5).iterrows()]}
        return {"as_of": state.as_of.isoformat(), "stocks": stocks}

    def post_process(self, out: TechnicalReport, state, payload):
        keep = []
        for v in out.views:
            src = payload["stocks"].get(v.symbol)
            if src is None:
                continue
            v.indicators = src["indicators"]
            v.last_close = src["indicators"]["last_close"]
            v.support, v.resistance = src["support"], src["resistance"]
            if v.entry and v.last_close and abs(v.entry / v.last_close - 1) > 0.05:
                raise ValueError(f"{v.symbol}: entry {v.entry} is >5% away from last_close {v.last_close}")
            if v.bias is not Bias.NEUTRAL and not (v.entry and v.stop_loss and v.targets):
                raise ValueError(f"{v.symbol}: {v.bias.value} bias requires entry, stop_loss and targets")
            keep.append(v)
        out.views = keep
        out.sources = [Source(name=self.tools.prices.__class__.__name__ + " daily bars", timestamp=payload["as_of"])]
        return out
