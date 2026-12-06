"""Agent 7 — Trading Specialist (debate lead + synthesiser).

Flow:  for round in 1..max_rounds:
         every available specialist argues FOR/AGAINST per stock (parallel LLM calls, own system prompt)
         moderator (this agent) lists conflicts and tries to resolve them with evidence
         stop early if nothing is left unresolved
       final synthesis -> ranked picks with entry zone / stop / targets / R:R / confidence / reasons / risks
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from pydantic import BaseModel

from ..schemas import Conflict, DebateRound, DebateStatement, FinalPick, TradingSpecialistReport
from ..state import RunState
from .base import Agent
from .calendar import CalendarAgent
from .fundamental import FundamentalAnalyst
from .news import NewsAgent
from .scalp_selector import ScalpSelector
from .sentiment import SentimentAnalyst
from .technical import TechnicalAnalyst


class Statements(BaseModel):
    statements: list[DebateStatement]


class Ruling(BaseModel):
    conflicts: list[Conflict]
    notes: str = ""


class Synthesis(BaseModel):
    picks: list[FinalPick]
    debate_summary: str
    dropped: list[str] = []
    market_view: str = ""


DEBATE_RULES = """
You are now in the DEBATE stage. Argue from YOUR specialty and YOUR report only; do not invent data.
For each stock where you have a material view, give one statement: stance FOR (supports taking the trade),
AGAINST (argues to avoid it or to take the opposite side) or NEUTRAL, and a tight argument citing numbers from
your report. Max 8 statements in round 1. In round 2 respond ONLY to the listed open conflicts (rebut or concede).
Set `agent` to your own role name."""

MODERATOR = """ROLE: Trading Specialist — debate moderator and head of the desk.
Read the scoreboard (all agents' scores/biases/levels per stock) and the debate statements. List the CONFLICTS that
matter for the decision (e.g. technical LONG vs negative news; strong fundamentals vs bearish sentiment; event risk
inside the holding window). For each, state whether you can RESOLVE it using the evidence and how
(e.g. "event risk is after the exit date", "negative news already priced in: price held support").
Mark resolved=false when the evidence genuinely conflicts. Empty list if the agents broadly agree."""

SYNTH = """ROLE: Trading Specialist — final decision.
Using the scoreboard, the debate rounds and the moderator rulings, produce the FINAL ranked list of exactly
`expected_picks` stocks (fewer only if the shortlist is smaller) for next week. For every pick:
direction ACCUMULATE (long) or SHORT; entry_low/entry_high zone near the last close; a stop-loss (mandatory);
1-3 targets; risk_reward (to first target vs stop, from the mid of the entry zone); confidence_pct 0-100
(lower it for unresolved conflicts, missing agent reports, event risk inside the week); 2-4 key_reasons; 2-4 key_risks.
Rules: ACCUMULATE: stop < entry_low <= entry_high < targets. SHORT: targets < entry_low <= entry_high < stop.
Prefer levels from the Technical report; adjust only with justification. Use ONLY symbols from the shortlist.
Prefer setups with risk_reward >= 1.5. Do not pick a stock with a hard unresolved red flag.
debate_summary: 5-10 lines on what was argued, which conflicts were resolved and how, and which stocks were dropped and why.
market_view: 2-3 lines using the sentiment report. Rank 1 = highest conviction."""


class TradingSpecialist(Agent):
    name = "trading_specialist"
    tool_names = ["(consumes all agent reports)"]
    output_model = TradingSpecialistReport
    system_prompt = MODERATOR

    DEBATERS = {"scalp_selector": ScalpSelector, "fundamental": FundamentalAnalyst, "sentiment": SentimentAnalyst,
                "technical": TechnicalAnalyst, "news": NewsAgent, "calendar": CalendarAgent}

    # ---- evidence assembly -------------------------------------------------
    def _scoreboard(self, state: RunState) -> dict[str, dict]:
        board: dict[str, dict] = {s: {"last_close": state.last_close(s)} for s in state.shortlist_symbols}
        for c in state.shortlist.candidates:
            board[c.symbol]["scalp"] = {"score": c.scalp_score, "setup": c.setup, "reasons": c.reasons[:3]}
        if state.fundamental:
            for v in state.fundamental.views:
                if v.symbol in board:
                    board[v.symbol]["fundamental"] = {"score": v.score, "red_flags": v.red_flags, "summary": v.summary}
        if state.sentiment:
            for v in state.sentiment.stocks:
                if v.symbol in board:
                    board[v.symbol]["sentiment"] = {"score": v.score, "why": v.rationale}
        if state.technical:
            for v in state.technical.views:
                if v.symbol in board:
                    board[v.symbol]["technical"] = {"score": v.score, "bias": v.bias.value, "entry": v.entry,
                                                    "stop_loss": v.stop_loss, "targets": v.targets, "summary": v.summary}
        if state.news:
            for i in state.news.items:
                if i.symbol in board:
                    board[i.symbol].setdefault("news", []).append(
                        {"impact": i.impact.value, "headline": i.headline, "published_at": i.published_at})
        if state.calendar:
            for e in state.calendar.events:
                if e.symbol in board:
                    board[e.symbol].setdefault("events", []).append({"date": e.date, "type": e.type.value, "note": e.risk_note})
        return board

    def _missing_agents(self, state: RunState) -> list[str]:
        have = {"fundamental": state.fundamental, "sentiment": state.sentiment, "technical": state.technical,
                "news": state.news, "calendar": state.calendar}
        return [k for k, v in have.items() if v is None]

    def prepare(self, state: RunState) -> dict:
        if not state.shortlist:
            raise RuntimeError("no shortlist available")
        return {
            "as_of": state.as_of.isoformat(),
            "expected_picks": min(self.cfg.pipeline.final_picks, len(state.shortlist.candidates)),
            "missing_agent_reports": self._missing_agents(state),
            "scoreboard": self._scoreboard(state),
            "market": state.sentiment.model_dump(mode="json", exclude={"stocks", "sources"}) if state.sentiment else "unavailable",
            "market_events": [e.model_dump(mode="json", exclude={"source"}) for e in (state.calendar.events if state.calendar else [])
                              if e.symbol is None],
        }

    # ---- debate -----------------------------------------------------------------
    def _own_report(self, state: RunState, who: str) -> Any:
        rep = {"scalp_selector": state.shortlist, "fundamental": state.fundamental, "sentiment": state.sentiment,
               "technical": state.technical, "news": state.news, "calendar": state.calendar}[who]
        return rep.model_dump(mode="json", exclude={"sources"}) if rep else None

    def _debate_round(self, state, payload, rnd: int, open_conflicts: list[Conflict], prior: list[DebateRound]) -> list[DebateStatement]:
        valid = set(state.shortlist_symbols)

        def one(who: str) -> list[DebateStatement]:
            cls = self.DEBATERS[who]
            report = self._own_report(state, who)
            if report is None:
                return []
            body = {"round": rnd, "your_role": who, "your_report": report, "scoreboard": payload["scoreboard"],
                    "open_conflicts": [c.model_dump() for c in open_conflicts],
                    "previous_round_statements": [s.model_dump() for r in prior for s in r.statements] if prior else []}
            try:
                raw = self.llm.complete(f"debate_r{rnd}:{who}", cls.system_prompt + "\n" + DEBATE_RULES, body, Statements)
                sts = Statements.model_validate(raw).statements
            except Exception as e:  # one failed debater must not sink the debate
                state.warn(f"debate round {rnd}: {who} could not take part ({type(e).__name__}: {e})")
                return []
            out = []
            for s in sts:
                if s.symbol in valid:
                    s.agent = who
                    out.append(s)
            return out

        with ThreadPoolExecutor(max_workers=len(self.DEBATERS)) as ex:
            return [s for chunk in ex.map(one, self.DEBATERS) for s in chunk]

    def _moderate(self, payload, rnd, statements, final_round: bool) -> list[Conflict]:
        body = {"round": rnd, "final_round": final_round, "scoreboard": payload["scoreboard"],
                "statements": [s.model_dump() for s in statements]}
        sys_p = self.system + ("\nThis is the FINAL round: resolve what you can and be explicit about what stays unresolved." if final_round else "")
        return Ruling.model_validate(self.llm.complete(f"moderate_r{rnd}", sys_p, body, Ruling)).conflicts

    def run(self, state: RunState, payload: dict) -> TradingSpecialistReport:
        rounds: list[DebateRound] = getattr(self, "_rounds", None) or []
        open_conflicts: list[Conflict] = getattr(self, "_open", [])
        for rnd in ([] if rounds else range(1, self.cfg.pipeline.max_debate_rounds + 1)):  # reuse debate on retry
            statements = self._debate_round(state, payload, rnd, open_conflicts, rounds)
            conflicts = self._moderate(payload, rnd, statements, final_round=rnd == self.cfg.pipeline.max_debate_rounds) if statements else []
            rounds.append(DebateRound(round=rnd, statements=statements, conflicts=conflicts))
            open_conflicts = [c for c in conflicts if not c.resolved]
            if not open_conflicts:
                break
        self._rounds, self._open = rounds, open_conflicts
        body = {**payload, "debate_rounds": [r.model_dump() for r in rounds],
                "unresolved_conflicts": [c.model_dump() for c in open_conflicts],
                "validation_feedback": payload.get("validation_feedback")}
        synth = Synthesis.model_validate(self.llm.complete("synthesize", self.system.replace(MODERATOR, "") + "\n" + SYNTH, body, Synthesis))
        report = TradingSpecialistReport(picks=synth.picks, debate=rounds, debate_summary=synth.debate_summary,
                                         dropped=synth.dropped, market_view=synth.market_view)
        return self.post_process(report, state, payload)

    # ---- grounding checks -------------------------------------------------
    def post_process(self, out: TradingSpecialistReport, state, payload):
        valid = set(state.shortlist_symbols)
        bad = [p.symbol for p in out.picks if p.symbol not in valid]
        if bad:
            raise ValueError(f"picks not in shortlist: {bad}")
        n = payload["expected_picks"]
        if len(out.picks) != n:
            raise ValueError(f"expected exactly {n} picks, got {len(out.picks)}")
        cap = 70 if payload["missing_agent_reports"] else 100
        for p in out.picks:
            lc = state.last_close(p.symbol)
            if lc and abs(p.entry_mid / lc - 1) > 0.08:
                raise ValueError(f"{p.symbol}: entry zone {p.entry_low}-{p.entry_high} is >8% from last close {lc}")
            p.risk_reward = p.computed_risk_reward()  # never trust model arithmetic
            p.confidence_pct = min(p.confidence_pct, cap)
        out.picks.sort(key=lambda p: p.rank)
        for i, p in enumerate(out.picks, 1):
            p.rank = i
        return out
