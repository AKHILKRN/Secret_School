"""Assemble ResearchReport from RunState and render Markdown."""
from __future__ import annotations

from collections import Counter

from .schemas import ResearchReport, ScoreRow, now_iso
from .state import RunState


def build_report(state: RunState, mock: bool) -> ResearchReport:
    sp, snt = state.specialist, state.sentiment
    symbols = [p.symbol for p in sp.picks] if sp else state.shortlist_symbols
    fund = {v.symbol: v.score for v in (state.fundamental.views if state.fundamental else [])}
    sent = {v.symbol: v.score for v in (snt.stocks if snt else [])}
    tech = {v.symbol: v.score for v in (state.technical.views if state.technical else [])}
    scalp = {c.symbol: c.scalp_score for c in (state.shortlist.candidates if state.shortlist else [])}
    rows = []
    for s in symbols:
        if state.news is None:
            news = "unavailable (agent failed)"
        else:
            c = Counter(i.impact.value for i in state.news.items if i.symbol == s)
            news = ", ".join(f"{n} {k.lower()}" for k, n in c.items()) or "no items found"
        ev = "; ".join(f"{e.date} {e.type.value}" for e in (state.calendar.events if state.calendar else []) if e.symbol == s)
        rows.append(ScoreRow(symbol=s, scalp=scalp.get(s), fundamental=fund.get(s), sentiment=sent.get(s),
                             technical=tech.get(s), news=news, event_flag=ev or ("" if state.calendar else "unavailable")))
    if sp and sp.market_view:
        summary = sp.market_view
    elif snt:
        summary = f"{snt.market_mood.value} (score {snt.market_score}/10). {snt.index_trend}"
    else:
        summary = "unavailable (sentiment agent failed)"
    pick_syms = set(symbols)
    return ResearchReport(
        run_id=state.run_id, generated_at=now_iso(), market=state.cfg.market, mock_data=mock, market_summary=summary,
        picks=sp.picks if sp else [], score_matrix=rows,
        debate_summary=sp.debate_summary if sp else "unavailable (trading specialist did not run)",
        debate=sp.debate if sp else [], portfolio=state.portfolio_review,
        upcoming_events=state.calendar.events if state.calendar else [],
        news_highlights=[i for i in (state.news.items if state.news else []) if i.symbol in pick_syms or i.symbol is None][:25],
        agent_status=state.statuses, warnings=state.warnings + ([g for g in (state.calendar.gaps if state.calendar else [])]))


def _f(x, nd=2):
    return "—" if x is None else f"{x:.{nd}f}".rstrip("0").rstrip(".") if isinstance(x, float) else str(x)


def render_markdown(r: ResearchReport, ccy: str = "") -> str:
    L: list[str] = [f"# Weekly Trading Research — {r.market} — {r.generated_at[:10]}", ""]
    if r.mock_data:
        L += ["> ⚠️ **MOCK DATA DRY RUN** — all prices, news, fundamentals and analysis below are synthetic test data. Not real.", ""]
    L += [f"> {r.disclaimer}", "", f"_Run `{r.run_id}` · generated {r.generated_at}_", "",
          "## Market summary", r.market_summary, ""]
    failed = [s for s in r.agent_status if s.status in ("failed", "skipped", "fallback")]
    if failed or r.warnings:
        L += ["## ⚠️ Flags"]
        L += [f"- **{s.agent}**: {s.status.upper()} — {s.error}" for s in failed]
        L += [f"- {w}" for w in dict.fromkeys(r.warnings)] + [""]
    L += [f"## Top {len(r.picks)} picks (next week)", ""]
    if r.picks:
        L += [f"| # | Symbol | Direction | Entry zone ({ccy}) | Stop-loss | Targets | R:R | Confidence |", "|---|---|---|---|---|---|---|---|"]
        for p in r.picks:
            L.append(f"| {p.rank} | **{p.symbol}** | {p.direction.value} | {_f(p.entry_low)}–{_f(p.entry_high)} | {_f(p.stop_loss)} | "
                     f"{', '.join(_f(t) for t in p.targets)} | {_f(p.risk_reward)} | {p.confidence_pct:.0f}% |")
        L.append("")
        for p in r.picks:
            L += [f"### {p.rank}. {p.symbol} — {p.direction.value}",
                  "**Why:** " + "; ".join(p.key_reasons), "", "**Risks:** " + "; ".join(p.key_risks), ""]
    else:
        L += ["_No picks produced this run._", ""]
    L += ["## Agent score matrix (0-10; — = unavailable)", "",
          "| Symbol | Scalp | Fundamental | Sentiment | Technical | News | Events |", "|---|---|---|---|---|---|---|"]
    L += [f"| {x.symbol} | {_f(x.scalp,1)} | {_f(x.fundamental,1)} | {_f(x.sentiment,1)} | {_f(x.technical,1)} | {x.news} | {x.event_flag or '—'} |"
          for x in r.score_matrix]
    L += ["", "## Debate summary", r.debate_summary, ""]
    for d in r.debate:
        L.append(f"**Round {d.round}** — {len(d.statements)} statements, {len(d.conflicts)} conflicts "
                 f"({sum(1 for c in d.conflicts if c.resolved)} resolved)")
        L += [f"- {c.symbol}: {c.issue} → {'resolved: ' + c.resolution if c.resolved else '**unresolved**'}" for c in d.conflicts]
    L += ["", "## Portfolio review"]
    if r.portfolio:
        L += [r.portfolio.summary, "", "| Symbol | Action | Qty Δ | Weight | Reason |", "|---|---|---|---|---|"]
        L += [f"| {a.symbol} | **{a.action.value}** | {a.suggested_qty_change or '—'} | {_f(a.weight_pct)}% | {a.reason} |" for a in r.portfolio.actions]
        if r.portfolio.sector_exposure_pct:
            L += ["", "**Sector exposure:** " + ", ".join(f"{k} {v}%" for k, v in sorted(r.portfolio.sector_exposure_pct.items(), key=lambda kv: -kv[1]))]
        L += [f"- ⚠️ {w}" for w in r.portfolio.warnings]
        if r.portfolio.new_ideas_not_held:
            L += ["", "**Picks not currently held:** " + ", ".join(r.portfolio.new_ideas_not_held)]
    else:
        L.append("_Not available this run._")
    L += ["", "## Upcoming events", ""]
    L += [f"- {e.date} · {e.type.value} · {e.symbol or 'MARKET'} — {e.description}" + (f" _({e.risk_note})_" if e.risk_note else "")
          + (f" [source: {e.source.name}]" if e.source else "") for e in r.upcoming_events] or ["_None found (see gaps above)._"]
    L += ["", "## News highlights (unverified headlines)", ""]
    L += [f"- [{n.symbol or n.scope}] **{n.impact.value}** — [{n.headline}]({n.url}) · {n.published_at}" for n in r.news_highlights] or ["_None._"]
    L += ["", "## Agent status", "", "| Agent | Status | Attempts | Time (s) |", "|---|---|---|---|"]
    L += [f"| {s.agent} | {s.status} | {s.attempts} | {s.duration_s} |" for s in r.agent_status]
    L += ["", "---", f"_{r.disclaimer}_", ""]
    return "\n".join(L)
