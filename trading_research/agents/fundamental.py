"""Agent 2 — Fundamental Analyst."""
from __future__ import annotations

from ..schemas import FundamentalReport, Source
from ..state import RunState
from .base import Agent

METRICS = ["revenue_growth_pct", "profit_growth_pct", "operating_margin_pct", "debt_to_equity",
           "roe_pct", "roce_pct", "pe", "peer_pe", "promoter_holding_pct"]


class FundamentalAnalyst(Agent):
    name = "fundamental"
    tool_names = ["fundamentals.get"]
    output_model = FundamentalReport
    system_prompt = """ROLE: Fundamental Analyst.
For each shortlisted stock assess: revenue & profit growth, margins, leverage (debt/equity), ROE/ROCE,
valuation (P/E vs peer P/E), promoter holding, and red flags (high leverage, falling margins, negative
growth, low/declining promoter holding, stretched valuation). Score 0-10 (10 = fundamentally strongest).
If most core metrics are unavailable, set score to null — do not guess. Mention how fundamentals matter for a
1-week trade (e.g. a weak balance sheet raises gap-down risk; strong fundamentals support dip-buying).
Copy metric values exactly from the input; the system will overwrite them with tool data anyway.
Return one view per input symbol."""

    def prepare(self, state: RunState) -> dict:
        res = self.pmap(lambda s: (s, self.tools.fundamentals.get(s)), state.shortlist_symbols)
        return {"as_of": state.as_of.isoformat(), "stocks": {s: r.to_payload() for s, r in res}}

    def post_process(self, out: FundamentalReport, state, payload):
        views = []
        for v in out.views:
            src = payload["stocks"].get(v.symbol)
            if src is None:
                continue  # symbol not in shortlist
            data = (src.get("data") or {}) if src["status"] == "ok" else {}
            missing = []
            for m in METRICS:  # ground: metrics always equal tool data
                val = data.get(m)
                setattr(v, m, val)
                if val is None:
                    missing.append(m)
            v.unavailable_fields = missing
            if len(missing) > 6:  # near-total data gap: refuse to publish a score
                v.score = None
            views.append(v)
        out.views = views
        out.sources = [Source(name=src["source"]["name"] if src["status"] == "ok" else src["source"],
                              timestamp=src["source"].get("timestamp") if src["status"] == "ok" else None)
                       for src in list(payload["stocks"].values())[:1]]
        return out
