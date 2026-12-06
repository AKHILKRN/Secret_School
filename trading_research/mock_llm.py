"""Deterministic offline LLM stand-in for the dry run / tests.

It derives every answer from the input payload with simple heuristics, so the full pipeline (schemas,
grounding checks, debate loop, portfolio rules) is exercised without any API key. Output is NOT analysis.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from .llm import LLMClient


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


class MockLLM(LLMClient):
    def __init__(self, fail_tasks: set[str] | None = None):
        self.fail_tasks = fail_tasks or set()  # tests: force a task to raise
        self.calls: list[str] = []

    def complete(self, task: str, system: str, payload: dict, schema: type[BaseModel]) -> dict:
        self.calls.append(task)
        if task in self.fail_tasks:
            raise RuntimeError(f"forced failure for {task}")
        if task.startswith("debate_r"):
            return self._debate(task, payload)
        if task.startswith("moderate_r"):
            return self._moderate(payload)
        return getattr(self, f"_{task}")(payload)

    # 1 ------------------------------------------------------------------
    def _scalp_selector(self, p: dict) -> dict:
        out = []
        for c in sorted(p["candidates"], key=lambda c: -c["screen_score"])[: p["shortlist_size"]]:
            m = c["metrics"]
            setup = "volume spike" if (m["volume_ratio"] or 0) > 1.8 else "gap setup" if abs(m["gap_pct"] or 0) > 1 else "liquid range trader"
            out.append({"symbol": c["symbol"], "setup": setup, "scalp_score": min(10, c["screen_score"]), "metrics": m,
                        "reasons": [f"volume_ratio {m['volume_ratio']}", f"ATR {m['atr_pct']}% of price", f"20d turnover {m['turnover20']:.3g}"]})
        return {"candidates": out, "universe_size": p["universe_size"], "data_gaps": p["data_gaps"]}

    # 2 ------------------------------------------------------------------
    def _fundamental(self, p: dict) -> dict:
        views = []
        for sym, r in p["stocks"].items():
            if r["status"] != "ok":
                views.append({"symbol": sym, "score": None, "summary": "fundamentals unavailable", "red_flags": []})
                continue
            d = r["data"]
            s, flags = 5.0, []
            s += 1.5 if (d.get("revenue_growth_pct") or 0) > 10 else -1 if (d.get("revenue_growth_pct") or 0) < 0 else 0
            s += 1.5 if (d.get("profit_growth_pct") or 0) > 15 else -1.5 if (d.get("profit_growth_pct") or 0) < 0 else 0
            s += 1 if (d.get("roe_pct") or 0) > 15 else 0
            if (d.get("debt_to_equity") or 0) > 1.5:
                s -= 1.5
                flags.append(f"high debt/equity {d['debt_to_equity']}")
            if d.get("pe") and d.get("peer_pe") and d["pe"] > 1.4 * d["peer_pe"]:
                s -= 1
                flags.append("P/E well above peers")
            if (d.get("profit_growth_pct") or 0) < 0:
                flags.append("profit contracting")
            views.append({"symbol": sym, "score": round(max(0, min(10, s)), 1), "red_flags": flags,
                          "summary": f"growth rev {d.get('revenue_growth_pct')}% / profit {d.get('profit_growth_pct')}%, ROE {d.get('roe_pct')}%"})
        return {"views": views}

    # 3 ------------------------------------------------------------------
    def _sentiment(self, p: dict) -> dict:
        snap = p["market_snapshot"].get("data") or {}
        idx = snap.get("index") or {}
        score = 5 + (1.5 if (idx.get("ret_20d_pct") or 0) > 1 else -1.5 if (idx.get("ret_20d_pct") or 0) < -1 else 0) \
                  + (1 if idx.get("above_sma50") else -1 if idx.get("above_sma50") is False else 0) \
                  - (1 if ((snap.get("vix") or {}).get("last") or 0) > 20 else 0)
        score = max(0, min(10, score))
        stocks = []
        for sym, s in p["stocks"].items():
            if s is None:
                stocks.append({"symbol": sym, "score": None, "rationale": "price data unavailable"})
                continue
            sc = 5 + (1.5 if (s["ret_5d_pct"] or 0) > 2 else -1.5 if (s["ret_5d_pct"] or 0) < -2 else 0) + (0.5 if score > 6 else -0.5 if score < 4 else 0)
            stocks.append({"symbol": sym, "score": round(max(0, min(10, sc)), 1),
                           "rationale": f"5d {s['ret_5d_pct']}%, RSI {s['rsi14']}, sector {s['sector']}"})
        sectors = snap.get("sectors") or {}
        return {"market_mood": "BULLISH" if score >= 6.5 else "BEARISH" if score <= 3.5 else "NEUTRAL", "market_score": score,
                "index_trend": f"index 5d {idx.get('ret_5d_pct')}%, 20d {idx.get('ret_20d_pct')}%, above SMA50: {idx.get('above_sma50')}",
                "vix_comment": "subdued" if ((snap.get("vix") or {}).get("last") or 99) < 16 else "elevated",
                "sector_rotation": ", ".join(f"{k} {v:+.1f}%" for k, v in sorted(sectors.items(), key=lambda kv: -kv[1])) or "unavailable",
                "stocks": stocks}

    # 4 ------------------------------------------------------------------
    def _technical(self, p: dict) -> dict:
        views = []
        for sym, s in p["stocks"].items():
            if s is None:
                continue
            i = s["indicators"]
            c, atr = i["last_close"], i["atr14"]
            up = c > (i["sma50"] or c) and (i["macd_hist"] or 0) > 0 and (i["rsi14"] or 50) < 75
            dn = c < (i["sma50"] or c) and (i["macd_hist"] or 0) < 0 and (i["rsi14"] or 50) > 25
            v: dict[str, Any] = {"symbol": sym, "bias": "LONG" if up else "SHORT" if dn else "NEUTRAL",
                                 "score": round(5 + 2 * (up or dn) + (1 if (i["volume_ratio"] or 0) > 1.2 else 0), 1),
                                 "patterns": [], "summary": f"close {c} vs SMA50 {i['sma50']}, RSI {i['rsi14']}, MACD hist {i['macd_hist']}"}
            if up:
                v.update(entry=c, stop_loss=round(c - 1.2 * atr, 2), targets=[round(c + 2 * atr, 2), round(c + 3 * atr, 2)])
            elif dn:
                v.update(entry=c, stop_loss=round(c + 1.2 * atr, 2), targets=[round(c - 2 * atr, 2), round(c - 3 * atr, 2)])
            views.append(v)
        return {"views": views}

    # 5 ------------------------------------------------------------------
    def _news(self, p: dict) -> dict:
        items = []
        for sym, r in p["stocks"].items():
            if r["status"] != "ok":
                continue
            for it in r["data"]:
                h = it["headline"].lower()
                impact = "POSITIVE" if any(k in h for k in ("beats", "expansion")) else "NEGATIVE" if any(k in h for k in ("regulatory", "muted")) else "NEUTRAL"
                items.append({"symbol": sym, "scope": "STOCK", "headline": it["headline"], "summary": it["summary"] or it["headline"],
                              "impact": impact, "url": it["url"], "published_at": it["published_at"]})
        return {"items": items}

    # 6 ------------------------------------------------------------------
    def _calendar(self, p: dict) -> dict:
        cand, port = set(p["candidate_symbols"]), set(p["portfolio_symbols"])
        evs = []
        for e in p["events"]:
            rel = "MARKET" if e["symbol"] is None else "BOTH" if e["symbol"] in cand & port else "PORTFOLIO" if e["symbol"] in port else "CANDIDATE"
            note = {"EARNINGS": "results can gap the stock either way; avoid holding size through the print",
                    "FNO_EXPIRY": "expiry-day volatility / pinning", "DIVIDEND": "price adjusts ex-date"}.get(e["type"], "check details")
            evs.append({**{k: e[k] for k in ("date", "type", "description", "symbol")}, "relates_to": rel, "risk_note": note})
        return {"events": evs, "window_start": p["window_start"], "window_end": p["window_end"], "gaps": []}

    # 7a debate ----------------------------------------------------------
    def _views(self, who: str, rep: dict) -> list[tuple[str, str, str]]:
        """(symbol, stance, argument) from each agent's own report."""
        out = []
        if who == "scalp_selector":
            out = [(c["symbol"], "FOR", f"scalp score {c['scalp_score']:.1f}: {c['setup']}") for c in rep["candidates"] if c["scalp_score"] >= 6.5]
        elif who == "fundamental":
            for v in rep["views"]:
                if v["score"] is not None and v["score"] >= 6.5:
                    out.append((v["symbol"], "FOR", f"fundamental score {v['score']}: {v['summary']}"))
                elif v["score"] is not None and v["score"] <= 4:
                    out.append((v["symbol"], "AGAINST", f"fundamental score {v['score']}; flags {v['red_flags']}"))
        elif who == "sentiment":
            for v in rep["stocks"]:
                if v["score"] is not None and v["score"] >= 6.5:
                    out.append((v["symbol"], "FOR", f"sentiment {v['score']}: {v['rationale']}"))
                elif v["score"] is not None and v["score"] <= 4:
                    out.append((v["symbol"], "AGAINST", f"sentiment {v['score']}: {v['rationale']}"))
        elif who == "technical":
            for v in rep["views"]:
                if v["bias"] != "NEUTRAL":
                    out.append((v["symbol"], "FOR", f"{v['bias']} setup, score {v['score']}: {v['summary']}"))
        elif who == "news":
            for v in rep["items"]:
                if v["impact"] == "NEGATIVE":
                    out.append((v["symbol"], "AGAINST", f"negative headline: {v['headline']}"))
                elif v["impact"] == "POSITIVE":
                    out.append((v["symbol"], "FOR", f"positive headline: {v['headline']}"))
        elif who == "calendar":
            out = [(e["symbol"], "AGAINST", f"{e['type']} on {e['date']}: event risk") for e in rep["events"] if e["symbol"]]
        return out

    def _debate(self, task: str, p: dict) -> dict:
        who, rep = p["your_role"], p["your_report"]
        views = self._views(who, rep)
        if p["round"] == 2:
            focus = {c["symbol"] for c in p["open_conflicts"]}
            views = [(s, st, a) for s, st, a in views if s in focus]
            views = [(s, "NEUTRAL" if st == "AGAINST" else st, "round 2 rebuttal: " + a) for s, st, a in views]
        return {"statements": [{"agent": who, "symbol": s, "stance": st, "argument": a} for s, st, a in views[:8]]}

    def _moderate(self, p: dict) -> dict:
        by: dict[str, dict[str, int]] = {}
        for s in p["statements"]:
            by.setdefault(s["symbol"], {"FOR": 0, "AGAINST": 0, "NEUTRAL": 0})[s["stance"]] += 1
        conflicts = []
        for sym, c in by.items():
            if c["FOR"] and c["AGAINST"]:
                ok = c["FOR"] >= 2 * c["AGAINST"] or (p["final_round"] and c["FOR"] > c["AGAINST"])
                conflicts.append({"symbol": sym, "issue": f"{c['FOR']} agents for vs {c['AGAINST']} against", "resolved": ok,
                                  "resolution": "supporting evidence outweighs the objection; size down" if ok else ""})
        return {"conflicts": conflicts}

    # 7b synth -----------------------------------------------------------
    def _synthesize(self, p: dict) -> dict:
        unresolved = {c["symbol"] for c in p["unresolved_conflicts"]}
        scored = []
        for sym, b in p["scoreboard"].items():
            t = b.get("technical") or {}
            comp = _mean([(b.get("scalp") or {}).get("score"), (b.get("fundamental") or {}).get("score"),
                          (b.get("sentiment") or {}).get("score"), t.get("score")])
            if comp is None or not b.get("last_close"):
                continue
            comp -= 1.5 if sym in unresolved else 0
            scored.append((comp, sym, b))
        scored.sort(key=lambda x: -x[0])
        picks = []
        for comp, sym, b in scored[: p["expected_picks"]]:
            t, lc = b.get("technical") or {}, b["last_close"]
            bias = t.get("bias", "NEUTRAL")
            if bias == "NEUTRAL":
                bias = "LONG" if ((b.get("sentiment") or {}).get("score") or 5) >= 5 else "SHORT"
            long = bias == "LONG"
            entry = t.get("entry") or lc
            lo, hi = round(entry * 0.997, 2), round(entry * 1.003, 2)
            if t.get("stop_loss") and t.get("targets"):
                stop, targets = t["stop_loss"], t["targets"]
            else:
                stop, targets = (lc * 0.97, [lc * 1.045]) if long else (lc * 1.03, [lc * 0.955])
            stop = min(stop, lo * 0.99) if long else max(stop, hi * 1.01)
            targets = [round(x, 2) for x in targets if (x > hi if long else x < lo)] or [round(entry * (1.045 if long else 0.955), 2)]
            reasons = [x for x in [f"composite score {comp:.1f}/10", (b.get("technical") or {}).get("summary"),
                                   (b.get("fundamental") or {}).get("summary"), (b.get("sentiment") or {}).get("why")] if x]
            risks = [f"{e['type']} on {e['date']}" for e in b.get("events", [])] + \
                    [n["headline"] for n in b.get("news", []) if n["impact"] == "NEGATIVE"]
            if sym in unresolved:
                risks.append("agent conflict unresolved after debate")
            picks.append({"rank": len(picks) + 1, "symbol": sym, "direction": "ACCUMULATE" if long else "SHORT",
                          "entry_low": lo, "entry_high": hi, "stop_loss": round(stop, 2), "targets": targets, "risk_reward": 1.0,
                          "confidence_pct": round(max(20, min(85, comp * 9)), 0), "key_reasons": reasons[:4],
                          "key_risks": risks[:4] or ["broad market reversal", "gap through stop-loss"]})
        dropped = [s for _, s, _ in scored[p["expected_picks"]:]]
        n_rounds = len(p["debate_rounds"])
        return {"picks": picks, "dropped": dropped,
                "debate_summary": f"[MOCK] {n_rounds} debate round(s); {len(p['unresolved_conflicts'])} conflict(s) left unresolved. "
                                  f"Picks ranked by composite of scalp/fundamental/sentiment/technical scores; {len(dropped)} shortlisted stocks dropped on lower composite.",
                "market_view": f"[MOCK] market mood from sentiment agent: {(p['market'] or {}).get('market_mood', 'unavailable') if isinstance(p['market'], dict) else 'unavailable'}"}

    # 8 ------------------------------------------------------------------
    def _portfolio_review(self, p: dict) -> dict:
        limit = p["rules"]["max_single_position_pct"]
        acts = []
        for h in p["holdings"]:
            fp, ev = h["final_pick"], h["events"]
            if fp and fp["direction"] == "SHORT":
                a, q, why = "REDUCE", -(h["qty"] // 2), f"ranked #{fp['rank']} SHORT idea this week; trim half"
            elif fp and fp["direction"] == "ACCUMULATE" and h["weight_pct"] < limit - 5:
                a, q, why = "ADD", max(1, h["qty"] // 10), f"ranked #{fp['rank']} ACCUMULATE idea; headroom under {limit}% cap"
            elif h["weight_pct"] > limit:
                a, q, why = "REDUCE", -max(1, h["qty"] // 5), f"weight {h['weight_pct']}% exceeds {limit}% single-position limit"
            elif any("EARNINGS" in e for e in ev):
                a, q, why = "HOLD", None, f"results event ahead ({ev[0]}); keep size, do not add"
            else:
                a, q, why = "HOLD", None, "no new signal in this run's analysis"
            acts.append({"symbol": h["symbol"], "action": a, "reason": why, "suggested_qty_change": q, "related_events": ev})
        return {"actions": acts, "warnings": [], "summary": "[MOCK] rule-based portfolio suggestions"}
