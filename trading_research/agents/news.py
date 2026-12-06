"""Agent 5 — News & Recent Events."""
from __future__ import annotations

from ..schemas import NewsReport, Source
from ..state import RunState
from .base import Agent


class NewsAgent(Agent):
    name = "news"
    tool_names = ["news.search"]
    output_model = NewsReport
    system_prompt = """ROLE: News & Recent Events Agent.
Using ONLY the supplied headlines, extract what matters for each stock (and its sector/macro backdrop) over the next
week: results/guidance, corporate actions, regulatory or legal actions, management changes, order wins, macro/sector
events. For each item give: symbol (null if sector/macro), scope, a headline, a one-sentence summary, impact
(POSITIVE / NEGATIVE / NEUTRAL for the stock price), the url and published_at EXACTLY as supplied.
Do not add items that are not in the input. List symbols with no usable news in symbols_without_news.
Prefer fewer, material items (max 3 per symbol). Treat headlines as unverified reports."""

    def prepare(self, state: RunState) -> dict:
        syms = list(dict.fromkeys(state.shortlist_symbols + state.holding_symbols))
        res = self.pmap(lambda s: (s, self.tools.news.search(s, days=7)), syms)
        return {"as_of": state.as_of.isoformat(), "stocks": {s: r.to_payload() for s, r in res}}

    def post_process(self, out: NewsReport, state, payload):
        lookup = {}
        for sym, p in payload["stocks"].items():
            if p["status"] == "ok":
                for it in p["data"]:
                    lookup[it["url"]] = (sym, it)
        keep = []
        for item in out.items:
            hit = lookup.get(item.url)
            if not hit:  # URL not provided by the tool => possibly invented; drop
                continue
            sym, src = hit
            item.published_at = src["published_at"]  # timestamps come from the source, not the model
            if item.scope == "STOCK":
                item.symbol = sym
            keep.append(item)
        out.items = keep
        covered = {i.symbol for i in keep if i.symbol}
        out.symbols_without_news = [s for s in payload["stocks"] if s not in covered]
        out.sources = [Source(name=p["source"]["name"], timestamp=p["source"].get("timestamp"))
                       for p in list(payload["stocks"].values())[:1] if p["status"] == "ok"]
        return out
