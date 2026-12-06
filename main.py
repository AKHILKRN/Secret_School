#!/usr/bin/env python3
"""CLI:  python main.py run [--mock] | evaluate | schedule      (research only — never places orders)"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date

from trading_research import paper_trade
from trading_research.config import load_settings
from trading_research.llm import AnthropicLLM, ClaudeCLILLM
from trading_research.mock_llm import MockLLM
from trading_research.notify import notify
from trading_research.orchestrator import Orchestrator
from trading_research.tools import build_toolbox


def cmd_run(args) -> int:
    cfg = load_settings(args.config, args.market)
    tools = build_toolbox(cfg, use_mock=args.mock)
    llm = MockLLM() if args.mock else (ClaudeCLILLM(cfg.llm) if cfg.llm.provider == "claude_cli" else AnthropicLLM(cfg.llm))
    orch = Orchestrator(cfg, tools, llm)
    report, md = orch.run()
    n = paper_trade.record(report, cfg.resolve(cfg.paper_trade_log), cfg.pipeline.holding_period_days)
    print(md)
    print(f"\n[saved] {orch.logger.dir}  ({n} suggestions added to paper-trade log)", file=sys.stderr)
    if not args.no_notify and not args.mock:
        notify(report, md, cfg.notify.get("telegram", False) or args.telegram, cfg.notify.get("email", False) or args.email)
    elif args.telegram or args.email:
        notify(report, md, args.telegram, args.email)
    return 0 if report.picks else 2


def cmd_evaluate(args) -> int:
    cfg = load_settings(args.config, args.market)
    tools = build_toolbox(cfg, use_mock=args.mock)

    def bars(sym: str, since: date):
        r = tools.prices.history(sym, cfg.pipeline.history_days)
        return r.data if r.available else None

    summary = paper_trade.evaluate_all(cfg.resolve(cfg.paper_trade_log), bars, include_mock=args.mock)
    print(json.dumps(summary, indent=2))
    return 0


def cmd_schedule(args) -> int:
    from apscheduler.schedulers.blocking import BlockingScheduler
    from apscheduler.triggers.cron import CronTrigger
    cfg = load_settings(args.config, args.market)
    sch = BlockingScheduler(timezone=cfg.schedule.get("timezone", "UTC"))
    for r in cfg.schedule["runs"]:
        hh, mm = r["time"].split(":")
        sch.add_job(lambda: cmd_run(argparse.Namespace(config=args.config, market=args.market, mock=False,
                                                       no_notify=False, telegram=False, email=False)),
                    CronTrigger(day_of_week=r["day"], hour=int(hh), minute=int(mm)), misfire_grace_time=3600)
        print(f"scheduled {r['day']} {r['time']} {cfg.schedule.get('timezone')}")
    sch.start()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-agent trading research (research only; no orders).")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--market", help="override config market (e.g. US)")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="produce this run's report")
    r.add_argument("--mock", action="store_true", help="offline dry run with synthetic data + mock LLM")
    r.add_argument("--no-notify", action="store_true")
    r.add_argument("--telegram", action="store_true")
    r.add_argument("--email", action="store_true")
    r.set_defaults(fn=cmd_run)
    e = sub.add_parser("evaluate", help="score past suggestions in the paper-trade log")
    e.add_argument("--mock", action="store_true")
    e.set_defaults(fn=cmd_evaluate)
    s = sub.add_parser("schedule", help="long-running scheduler using config.yaml schedule")
    s.set_defaults(fn=cmd_schedule)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(asctime)s %(name)s %(message)s")
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
