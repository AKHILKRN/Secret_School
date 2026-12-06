"""Agent 8 — Portfolio Review."""
from __future__ import annotations

from collections import defaultdict

from ..schemas import PortfolioActionType, PortfolioReview
from ..state import RunState
from .base import Agent


class PortfolioReviewAgent(Agent):
    name = "portfolio_review"
    tool_names = ["prices.history"]
    output_model = PortfolioReview
    system_prompt = """ROLE: Portfolio Review Agent.
Compare the current holdings with the final 10 picks, the news/technical/fundamental context and next week's event
calendar. For EACH holding decide HOLD / ADD / REDUCE / EXIT with a concrete reason and, for ADD/REDUCE/EXIT, a
suggested_qty_change (positive to add, negative to reduce; EXIT = -qty). Consider: overlap with a SHORT pick (conflict),
overlap with an ACCUMULATE pick (supports ADD only if within concentration limits), earnings/dividend/expiry events
inside the week, deteriorating technicals or fundamentals, and the supplied concentration/sector warnings.
Keep sector exposure within the stated limits; prefer reducing over-weight sectors to funding new ideas.
Never recommend a trade without citing the evidence from the input. Position sizing: state sizes in shares, and keep any
single add small (<= the headroom to max_single_position_pct). This is a suggestion list for a human, not an order."""

    def prepare(self, state: RunState) -> dict:
        rules = self.cfg.portfolio_rules
        rows, total = [], 0.0
        picks = {p.symbol: p for p in (state.specialist.picks if state.specialist else [])}
        for h in state.holdings:
            df = self.history(state, h.symbol)
            last = float(df["Close"].iloc[-1]) if df is not None else None
            val = h.qty * (last if last is not None else h.avg_price)
            total += val
            rows.append({"symbol": h.symbol, "qty": h.qty, "avg_price": h.avg_price, "last_price": last,
                         "value": round(val, 2), "valued_at_cost": last is None})
        sector_val: dict[str, float] = defaultdict(float)
        warnings: list[str] = []
        for r in rows:
            r["weight_pct"] = round(r["value"] / total * 100, 2) if total else 0.0
            r["pnl_pct"] = None if r["last_price"] is None else round((r["last_price"] / r["avg_price"] - 1) * 100, 2)
            r["sector"] = self.cfg.sectors.get(r["symbol"], "Unclassified")
            sector_val[r["sector"]] += r["value"]
            p = picks.get(r["symbol"])
            r["final_pick"] = {"rank": p.rank, "direction": p.direction.value, "confidence_pct": p.confidence_pct} if p else None
            if r["weight_pct"] > rules.max_single_position_pct:
                warnings.append(f"{r['symbol']} is {r['weight_pct']}% of the portfolio (limit {rules.max_single_position_pct}%)")
            if p and p.direction.value == "SHORT":
                warnings.append(f"{r['symbol']} is held long but is a SHORT idea this week")
            r["events"] = [f"{e.date} {e.type.value}: {e.description}" for e in (state.calendar.events if state.calendar else [])
                           if e.symbol == r["symbol"]]
            r["news"] = [f"{i.impact.value}: {i.headline}" for i in (state.news.items if state.news else []) if i.symbol == r["symbol"]][:3]
            t = next((v for v in (state.technical.views if state.technical else []) if v.symbol == r["symbol"]), None)
            r["technical"] = {"bias": t.bias.value, "score": t.score} if t else "not analysed this run"
            f = next((v for v in (state.fundamental.views if state.fundamental else []) if v.symbol == r["symbol"]), None)
            r["fundamental_score"] = f.score if f else "not analysed this run"
            if r["valued_at_cost"]:
                warnings.append(f"{r['symbol']}: live price unavailable, valued at cost")
        exposure = {k: round(v / total * 100, 2) for k, v in sector_val.items()} if total else {}
        for k, v in exposure.items():
            if k != "Unclassified" and v > rules.max_sector_pct:
                warnings.append(f"sector {k} is {v}% of the portfolio (limit {rules.max_sector_pct}%)")
        if exposure.get("Unclassified", 0) > 0:
            warnings.append(f"{exposure['Unclassified']}% of the portfolio has no sector mapping (add to config.yaml `sectors`)")
        return {"as_of": state.as_of.isoformat(), "rules": rules.model_dump(), "holdings": rows,
                "sector_exposure_pct": exposure, "deterministic_warnings": warnings,
                "final_picks": [{"symbol": p.symbol, "direction": p.direction.value, "rank": p.rank} for p in picks.values()],
                "market_events": [f"{e.date} {e.type.value}: {e.description}" for e in (state.calendar.events if state.calendar else []) if e.symbol is None]}

    def post_process(self, out: PortfolioReview, state, payload):
        rows = {r["symbol"]: r for r in payload["holdings"]}
        seen = {}
        for a in out.actions:
            if a.symbol in rows and a.symbol not in seen:
                seen[a.symbol] = a
        missing = [s for s in rows if s not in seen]
        if missing:
            raise ValueError(f"no action given for holdings: {missing}")
        for s, a in seen.items():
            r = rows[s]
            a.weight_pct = r["weight_pct"]
            q = a.suggested_qty_change
            if a.action is PortfolioActionType.HOLD:
                a.suggested_qty_change = None
            elif a.action is PortfolioActionType.EXIT:
                a.suggested_qty_change = -r["qty"]
            elif a.action is PortfolioActionType.REDUCE:
                if q is None or q == 0:
                    raise ValueError(f"{s}: REDUCE needs a suggested_qty_change")
                a.suggested_qty_change = -min(abs(q), r["qty"])
            elif a.action is PortfolioActionType.ADD:
                if q is None or q <= 0:
                    raise ValueError(f"{s}: ADD needs a positive suggested_qty_change")
        out.actions = list(seen.values())
        out.sector_exposure_pct = payload["sector_exposure_pct"]
        out.warnings = list(dict.fromkeys(payload["deterministic_warnings"] + out.warnings))
        held = set(rows)
        out.new_ideas_not_held = [p["symbol"] for p in payload["final_picks"] if p["symbol"] not in held]
        return out
