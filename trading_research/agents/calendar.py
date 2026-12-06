"""Agent 6 — Earnings & Event Calendar."""
from __future__ import annotations

from datetime import timedelta

from ..schemas import CalendarEvent, CalendarReport, EventType, Source
from ..state import RunState
from .base import Agent

LOOKAHEAD_DAYS = 8


class CalendarAgent(Agent):
    name = "calendar"
    tool_names = ["calendar.events", "config.manual_events"]
    output_model = CalendarReport
    system_prompt = """ROLE: Earnings & Event Calendar Agent.
Take the supplied events (company events from the data provider, derived F&O expiry dates, and manually
configured policy/other events) for the coming week, for BOTH candidate stocks and current portfolio holdings.
For each event keep date, type, description and symbol exactly as supplied; set relates_to
(CANDIDATE / PORTFOLIO / BOTH / MARKET) and write a short risk_note (e.g. results after close = gap risk,
ex-dividend = price adjusts, expiry = volatility/pinning). Do not add events that are not in the input.
Put missing information (e.g. 'earnings date unavailable for X') in gaps."""

    def _market_events(self, state: RunState, start, end) -> list[dict]:
        out = []
        d = start
        wd = self.cfg.mkt.fno_expiry_weekday
        while d <= end:
            if d.weekday() == wd:
                out.append({"date": d.isoformat(), "type": "FNO_EXPIRY", "symbol": None,
                            "description": f"Index F&O weekly expiry (rule from config: weekday={wd}; verify against exchange circular)",
                            "source": "derived from config.yaml"})
            d += timedelta(days=1)
        for e in self.cfg.manual_events:
            if e.get("date") and start.isoformat() <= str(e["date"]) <= end.isoformat():
                out.append({"date": str(e["date"]), "type": e.get("type", "OTHER"), "symbol": e.get("symbol"),
                            "description": e.get("description", ""), "source": "config.yaml manual_events"})
        return out

    def prepare(self, state: RunState) -> dict:
        start, end = state.as_of, state.as_of + timedelta(days=LOOKAHEAD_DAYS)
        syms = list(dict.fromkeys(state.shortlist_symbols + state.holding_symbols))
        r = self.tools.calendar.events(syms, start, end)
        events = (r.data if r.available else []) + self._market_events(state, start, end)
        events.sort(key=lambda e: e["date"])
        return {"window_start": start.isoformat(), "window_end": end.isoformat(),
                "candidate_symbols": state.shortlist_symbols, "portfolio_symbols": state.holding_symbols,
                "events": events, "provider_status": r.to_payload() if not r.available else {"status": "ok", "note": r.note}}

    def post_process(self, out: CalendarReport, state, payload):
        known = {(e["date"], e["type"], e["symbol"]): e for e in payload["events"]}
        got = {}
        for ev in out.events:
            k = (ev.date, ev.type.value, ev.symbol)
            if k in known:
                got[k] = ev
        for k, e in known.items():  # never lose a deterministic event
            if k not in got:
                got[k] = CalendarEvent(date=e["date"], type=EventType(e["type"]) if e["type"] in EventType.__members__ else EventType.OTHER,
                                       description=e["description"], symbol=e["symbol"])
            got[k].source = Source(name=known[k]["source"], timestamp=payload["window_start"])
        out.events = sorted(got.values(), key=lambda e: e.date)
        out.window_start, out.window_end = payload["window_start"], payload["window_end"]
        gaps = list(out.gaps)
        if payload["provider_status"].get("status") == "unavailable":
            gaps.append("company event provider unavailable: earnings/dividend dates not checked")
        have = {e.symbol for e in out.events if e.type is EventType.EARNINGS}
        if not have and payload["events"] is not None:
            gaps.append("no earnings dates found in window for any tracked symbol (provider coverage is limited)")
        out.gaps = list(dict.fromkeys(gaps))
        return out
