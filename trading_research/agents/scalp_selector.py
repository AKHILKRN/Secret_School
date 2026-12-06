"""Agent 1 — Scalp Stock Selector."""
from __future__ import annotations

import pandas as pd

from ..schemas import ScalpCandidate, ScalpShortlist, Source
from ..state import RunState
from ..tools import indicators as ind
from .base import Agent


class ScalpSelector(Agent):
    name = "scalp_selector"
    tool_names = ["prices.universe", "prices.history", "prices.quote"]
    critical = True
    output_model = ScalpShortlist
    system_prompt = """ROLE: Scalp Stock Selector.
From the pre-screened candidates (metrics computed from daily bars), pick the best names for short-horizon
scalp/swing-scalp trading next week. Favour: high liquidity (turnover, avg volume), volume spikes
(volume_ratio), tight spreads (spread_pct, if available), intraday volatility (atr_pct, range_pct) and
gap setups (gap_pct). Avoid illiquid or erratic names even if volatile.
Return `shortlist_size` candidates (or fewer if not enough qualify), each with: setup label,
2-4 specific reasons quoting the metrics, scalp_score 0-10, and the metrics you relied on (copy values; null if unavailable).
List data gaps (e.g. spread unavailable) in data_gaps."""

    def _screen(self, state: RunState) -> tuple[list[dict], list[str], int]:
        universe = self.tools.prices.universe()
        gaps: list[str] = []

        def one(sym):
            df = self.history(state, sym)
            return sym, (ind.summarize(df) if df is not None else None)

        rows = []
        for sym, m in self.pmap(one, universe):
            if m is None or m["avg_volume20"] is None:
                gaps.append(f"{sym}: price history unavailable")
                continue
            rows.append({"symbol": sym, **m})
        if not rows:
            return [], gaps, len(universe)
        df = pd.DataFrame(rows)
        # Deterministic rank score: liquidity 40%, volume spike 25%, volatility 20%, gap 15%
        rk = lambda col: df[col].fillna(df[col].min()).rank(pct=True)
        df["screen_score"] = (0.40 * rk("turnover20") + 0.25 * rk("volume_ratio") + 0.20 * rk("atr_pct")
                              + 0.15 * df["gap_pct"].abs().fillna(0).rank(pct=True)) * 10
        df = df.sort_values("screen_score", ascending=False).head(self.cfg.pipeline.scalp_prefilter)
        out = []
        for _, r in df.iterrows():
            q = self.tools.prices.quote(r["symbol"])
            spread = q.data.get("spread_pct") if q.available else None
            if spread is None:
                gaps.append(f"{r['symbol']}: bid/ask spread unavailable")
            out.append({"symbol": r["symbol"], "screen_score": round(float(r["screen_score"]), 2),
                        "metrics": {k: (None if pd.isna(r[k]) else round(float(r[k]), 4))
                                    for k in ("last_close", "avg_volume20", "turnover20", "volume_ratio",
                                              "atr_pct", "range_pct", "gap_pct", "day_change_pct", "rsi14")},
                        "spread_pct": spread})
        return out, gaps, len(universe)

    def prepare(self, state: RunState) -> dict:
        cands, gaps, n = self._screen(state)
        if not cands:
            raise RuntimeError("no price data available for any universe symbol")
        gaps = sorted(set(gaps))
        # keep payload small: summarise per-symbol gaps beyond 10
        if len(gaps) > 10:
            gaps = gaps[:10] + [f"... and {len(gaps) - 10} more data gaps"]
        return {"as_of": state.as_of.isoformat(), "market": state.cfg.market, "universe_size": n,
                "shortlist_size": self.cfg.pipeline.shortlist_size, "candidates": cands, "data_gaps": gaps}

    def post_process(self, out: ScalpShortlist, state: RunState, payload: dict) -> ScalpShortlist:
        valid = {c["symbol"] for c in payload["candidates"]}
        seen, keep = set(), []
        for c in out.candidates:
            if c.symbol in valid and c.symbol not in seen:
                seen.add(c.symbol)
                keep.append(c)
        if not keep:
            raise ValueError("shortlist contained no symbols from the candidate list")
        out.candidates = keep[: self.cfg.pipeline.shortlist_size]
        out.universe_size = payload["universe_size"]
        out.data_gaps = list(dict.fromkeys(out.data_gaps + payload["data_gaps"]))
        out.sources = [Source(name=self.tools.prices.__class__.__name__, timestamp=payload["as_of"])]
        return out

    def fallback(self, state: RunState, payload):
        """LLM failed: use the deterministic screen so downstream agents can still run (flagged)."""
        cands, gaps, n = self._screen(state)
        if not cands:
            return None
        top = cands[: self.cfg.pipeline.shortlist_size]
        return ScalpShortlist(
            candidates=[ScalpCandidate(symbol=c["symbol"], setup="deterministic screen (LLM unavailable)",
                                       reasons=[f"screen_score {c['screen_score']}"], scalp_score=min(10, c["screen_score"]),
                                       metrics=c["metrics"]) for c in top],
            universe_size=n, data_gaps=gaps + ["LLM selection failed; deterministic ranking used"])
