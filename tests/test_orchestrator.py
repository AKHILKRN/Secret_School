import json
from pathlib import Path

import pytest

from trading_research.config import load_settings
from trading_research.mock_llm import MockLLM
from trading_research.orchestrator import Orchestrator
from trading_research.runlog import RunLogger
from trading_research.schemas import ResearchReport
from trading_research.tools import build_toolbox
from trading_research.tools.news_rss import parse_rss

ROOT = Path(__file__).resolve().parents[1]


def run(tmp_path, llm=None, retries=0):
    cfg = load_settings(ROOT / "config.yaml")
    cfg.pipeline.agent_retries, cfg.pipeline.retry_backoff_s = retries, 0
    cfg.runs_dir = str(tmp_path / "runs")
    orch = Orchestrator(cfg, build_toolbox(cfg, use_mock=True), llm or MockLLM(), RunLogger(tmp_path / "runs"))
    report, md = orch.run()
    return report, md, orch


def test_full_mock_run(tmp_path):
    report, md, orch = run(tmp_path)
    assert len(report.picks) == 10
    assert all(s.status == "ok" for s in report.agent_status)
    for p in report.picks:  # every pick carries a stop-loss and coherent levels
        assert p.stop_loss and p.targets and p.risk_reward > 0
    assert "MOCK DATA" in md and "RESEARCH ONLY" in md
    assert ResearchReport.model_validate(json.loads((orch.logger.dir / "report.json").read_text()))
    d = orch.logger.dir
    for a in ("scalp_selector", "fundamental", "sentiment", "technical", "news", "calendar", "trading_specialist", "portfolio_review"):
        assert (d / f"{a}.input.json").exists() and (d / f"{a}.output.json").exists(), a
    assert list((d / "llm_calls").glob("*.json"))


def test_debate_runs_at_most_two_rounds(tmp_path):
    report, _, _ = run(tmp_path)
    assert 1 <= len(report.debate) <= 2


def test_failed_agent_is_flagged_and_pipeline_continues(tmp_path):
    report, md, _ = run(tmp_path, MockLLM(fail_tasks={"news"}))
    st = {s.agent: s for s in report.agent_status}
    assert st["news"].status == "failed" and st["news"].error
    assert len(report.picks) == 10 and st["trading_specialist"].status == "ok"
    assert "AGENT FAILED: news" in md
    assert all("unavailable" in r.news for r in report.score_matrix)


def test_scalp_failure_falls_back_to_deterministic_screen(tmp_path):
    report, md, _ = run(tmp_path, MockLLM(fail_tasks={"scalp_selector"}))
    st = {s.agent: s for s in report.agent_status}
    assert st["scalp_selector"].status == "fallback" and report.picks


def test_specialist_failure_skips_portfolio_review(tmp_path):
    report, _, _ = run(tmp_path, MockLLM(fail_tasks={"synthesize"}))
    st = {s.agent: s for s in report.agent_status}
    assert st["trading_specialist"].status == "failed" and st["portfolio_review"].status == "skipped"
    assert report.picks == [] and report.score_matrix  # still reports the shortlist's scores


def test_retry_with_validation_feedback(tmp_path):
    class Flaky(MockLLM):
        def __init__(self):
            super().__init__()
            self.n = 0

        def _technical(self, p):
            self.n += 1
            if self.n == 1:
                return {"views": [{"symbol": next(iter(p["stocks"])), "bias": "LONG", "entry": 100, "stop_loss": 120,
                                   "targets": [90], "score": 5, "summary": "bad"}]}  # invalid levels
            assert "validation_feedback" in p
            return super()._technical(p)

    report, _, _ = run(tmp_path, Flaky(), retries=1)
    tech = next(s for s in report.agent_status if s.agent == "technical")
    assert tech.status == "ok" and tech.attempts == 2


def test_news_urls_not_in_tool_data_are_dropped(tmp_path):
    class Inventor(MockLLM):
        def _news(self, p):
            out = super()._news(p)
            out["items"].append({"symbol": "TCS", "scope": "STOCK", "headline": "invented", "summary": "x",
                                 "impact": "POSITIVE", "url": "https://fake.example/made-up", "published_at": "now"})
            return out

    report, _, _ = run(tmp_path, Inventor())
    assert all("made-up" not in n.url for n in report.news_highlights)


def test_parse_rss_skips_undated_and_old_items():
    xml = """<rss><channel>
    <item><title>fresh</title><link>http://a</link><pubDate>{now}</pubDate><source>S</source></item>
    <item><title>old</title><link>http://b</link><pubDate>Mon, 01 Jan 2001 00:00:00 GMT</pubDate></item>
    <item><title>undated</title><link>http://c</link></item></channel></rss>"""
    from email.utils import format_datetime
    from datetime import datetime, timezone
    items = parse_rss(xml.format(now=format_datetime(datetime.now(timezone.utc))), days=7)
    assert [i["headline"] for i in items] == ["fresh"]
