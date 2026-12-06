"""Agent base class.

An agent = system prompt + data tools + pydantic output schema.
  prepare(state)  -> JSON payload (calls data tools; everything the LLM may use)
  run(...)        -> LLM call -> schema validation -> post_process (grounding checks vs tool data)
Retry / timeout / logging are handled by the orchestrator.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from typing import Any, ClassVar, Optional

from pydantic import BaseModel

from ..config import Settings
from ..llm import LLMClient
from ..state import RunState
from ..tools.base import Toolbox

COMMON_RULES = """
You are one specialist in a multi-agent trading research team for {market}-listed equities.
You produce RESEARCH for a human, never orders. Be precise, concise and evidence-based.
Never invent data: if a field is not in the input, output null / "unavailable" and mention the gap.
Cite the provided sources. Think in a 1-week horizon (next trading week).
"""


class Agent(ABC):
    name: ClassVar[str]
    system_prompt: ClassVar[str]
    output_model: ClassVar[type[BaseModel]]
    tool_names: ClassVar[list[str]] = []
    critical: ClassVar[bool] = False  # if True, orchestrator tries `fallback` on failure

    def __init__(self, cfg: Settings, tools: Toolbox, llm: LLMClient):
        self.cfg, self.tools, self.llm = cfg, tools, llm

    @property
    def system(self) -> str:
        return COMMON_RULES.format(market=self.cfg.mkt.country + f" ({self.cfg.market})") + "\n" + self.system_prompt

    @abstractmethod
    def prepare(self, state: RunState) -> dict: ...

    def post_process(self, out: Any, state: RunState, payload: dict) -> Any:
        return out

    def run(self, state: RunState, payload: dict) -> BaseModel:
        raw = self.llm.complete(self.name, self.system, payload, self.output_model)
        out = self.output_model.model_validate(raw)
        return self.post_process(out, state, payload)

    def fallback(self, state: RunState, payload: Optional[dict]) -> Optional[BaseModel]:
        return None

    # helpers -------------------------------------------------------------
    def pmap(self, fn, items, workers: int = 8) -> list:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(fn, items))

    def history(self, state: RunState, symbol: str):
        """Cached price history for a symbol, shared through RunState. Returns DataFrame or None."""
        df = state.history.get(symbol)
        if df is not None:
            return df
        r = self.tools.prices.history(symbol, self.cfg.pipeline.history_days)
        if r.available and len(r.data) >= 30:
            state.history[symbol] = r.data
            return r.data
        return None
