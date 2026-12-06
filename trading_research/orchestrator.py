"""Pipeline: 1 -> (2,3,4,5,6 in parallel) -> 7 -> 8, with retry / timeout / graceful degradation."""
from __future__ import annotations

import logging
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutTimeout
from datetime import date, datetime
from typing import Optional

from .agents import (CalendarAgent, FundamentalAnalyst, NewsAgent, PortfolioReviewAgent, ScalpSelector,
                     SentimentAnalyst, TechnicalAnalyst, TradingSpecialist)
from .agents.base import Agent
from .config import Settings
from .llm import LLMClient, LoggingLLM
from .report import build_report, render_markdown
from .runlog import RunLogger
from .schemas import AgentStatus, ResearchReport
from .state import RunState, load_portfolio
from .tools.base import Toolbox

log = logging.getLogger("orchestrator")

STATE_ATTR = {"scalp_selector": "shortlist", "fundamental": "fundamental", "sentiment": "sentiment",
              "technical": "technical", "news": "news", "calendar": "calendar",
              "trading_specialist": "specialist", "portfolio_review": "portfolio_review"}


class Orchestrator:
    def __init__(self, cfg: Settings, tools: Toolbox, llm: LLMClient, logger: Optional[RunLogger] = None):
        self.cfg, self.tools = cfg, tools
        self.logger = logger or RunLogger(cfg.resolve(cfg.runs_dir))
        self.llm = LoggingLLM(llm, self.logger, cfg.llm.model)

    def _agent(self, cls) -> Agent:
        return cls(self.cfg, self.tools, self.llm)

    # -- one agent with retry + timeout ----------------------------------------
    def _execute(self, agent: Agent, state: RunState) -> None:
        pc = self.cfg.pipeline
        t0, holder, err, out, feedback = time.time(), {}, None, None, None
        attempts = 0
        while attempts < 1 + pc.agent_retries:
            attempts += 1

            def attempt():
                if "payload" not in holder:
                    holder["payload"] = agent.prepare(state)
                    self.logger.agent(agent.name, "input", holder["payload"])
                if feedback:
                    holder["payload"]["validation_feedback"] = feedback
                return agent.run(state, holder["payload"])

            ex = ThreadPoolExecutor(max_workers=1)
            try:
                out = ex.submit(attempt).result(timeout=pc.agent_timeout_s)
                err = None
                break
            except FutTimeout:
                err, feedback = f"timeout after {pc.agent_timeout_s}s", None
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                feedback = err[:1500]
                self.logger.agent(agent.name, f"error_attempt{attempts}", {"error": err, "trace": traceback.format_exc()})
            finally:
                ex.shutdown(wait=False, cancel_futures=True)
            log.warning("%s attempt %d failed: %s", agent.name, attempts, err)
            if attempts < 1 + pc.agent_retries:
                time.sleep(pc.retry_backoff_s * attempts)

        status = "ok"
        if out is None and agent.critical:
            try:
                out = agent.fallback(state, holder.get("payload"))
                status = "fallback" if out is not None else "ok"
            except Exception as e:
                err = f"{err}; fallback failed: {e}"
        if out is None:
            status = "failed"
            state.warn(f"AGENT FAILED: {agent.name} — {err}. Its input is missing from this report.")
        else:
            if status == "fallback":
                state.warn(f"{agent.name} used deterministic fallback after error: {err}")
            self.logger.agent(agent.name, "output", out)
            setattr(state, STATE_ATTR[agent.name], out)
        state.statuses.append(AgentStatus(agent=agent.name, status=status, attempts=attempts,
                                          duration_s=round(time.time() - t0, 2), error=err if status != "ok" else None))

    # -- full run ---------------------------------------------------------------
    def run(self, as_of: Optional[date] = None) -> tuple[ResearchReport, str]:
        cfg = self.cfg
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        state = RunState(cfg=cfg, run_id=run_id, as_of=as_of or date.today())
        state.holdings, pw = load_portfolio(cfg.resolve(cfg.portfolio_file))
        for w in pw:
            state.warn(w)
        log.info("run %s market=%s mock=%s holdings=%d", run_id, cfg.market, self.tools.is_mock, len(state.holdings))

        self._execute(self._agent(ScalpSelector), state)                       # 1
        if state.shortlist:
            parallel = [self._agent(c) for c in (FundamentalAnalyst, SentimentAnalyst, TechnicalAnalyst, NewsAgent, CalendarAgent)]
            with ThreadPoolExecutor(max_workers=len(parallel)) as ex:           # 2-6
                list(ex.map(lambda a: self._execute(a, state), parallel))
            self._execute(self._agent(TradingSpecialist), state)                # 7
        else:
            for n in ("fundamental", "sentiment", "technical", "news", "calendar", "trading_specialist"):
                state.statuses.append(AgentStatus(agent=n, status="skipped", error="no shortlist"))
            state.warn("No shortlist: all downstream agents skipped; no picks produced.")
        if state.specialist and state.holdings:                                 # 8
            self._execute(self._agent(PortfolioReviewAgent), state)
        else:
            reason = "no final picks" if not state.specialist else "portfolio file empty/missing"
            state.statuses.append(AgentStatus(agent="portfolio_review", status="skipped", error=reason))

        report = build_report(state, mock=self.tools.is_mock)
        md = render_markdown(report, cfg.mkt.currency)
        self.logger.write("report.json", report)
        self.logger.write_text("report.md", md)
        self.logger.write("run_meta.json", {"run_id": run_id, "model": cfg.llm.model, "market": cfg.market,
                                            "providers": cfg.providers.model_dump(), "mock": self.tools.is_mock})
        return report, md
