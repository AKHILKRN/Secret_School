# Secret School — Multi-Agent Trading Research

Eight specialist agents analyse a market, debate through a Trading Specialist, and produce a **ranked list of 10 stocks
for next week** (ACCUMULATE or SHORT, each with entry zone, stop-loss, targets, R:R, confidence, reasons, risks) plus a
**portfolio review** against your `portfolio.csv`.

> **Research and suggestions only.** The system never places orders. Every pick carries a stop-loss and a disclaimer.
> Data is free/delayed; anything unavailable is reported as `unavailable`, never invented. Not investment advice.

## Pipeline

```
1 Scalp Selector ──► ┌ 2 Fundamental ┐
 (deterministic      │ 3 Sentiment   │
  screen + LLM)      │ 4 Technical   │──► 7 Trading Specialist ──► 8 Portfolio Review ──► report.md / report.json
                     │ 5 News        │    (debate ≤2 rounds,
                     └ 6 Calendar    ┘     then synthesis)           └─► paper-trade log ─► `evaluate`
                        (parallel)
```

| Agent | Module | Data tools it uses |
|---|---|---|
| 1 Scalp Stock Selector | `agents/scalp_selector.py` | prices (universe, history, quote/spread) |
| 2 Fundamental Analyst | `agents/fundamental.py` | fundamentals |
| 3 Market Sentiment | `agents/sentiment.py` | sentiment snapshot (index, VIX, sectors, FII/DII, PCR) |
| 4 Technical Analyst | `agents/technical.py` | prices + `tools/indicators.py` |
| 5 News & Events | `agents/news.py` | news |
| 6 Earnings & Event Calendar | `agents/calendar.py` | calendar + derived F&O expiry + `manual_events` |
| 7 Trading Specialist | `agents/trading_specialist.py` | all agent reports |
| 8 Portfolio Review | `agents/portfolio_review.py` | portfolio.csv + prices |

How each agent works: `prepare()` gathers data through tool interfaces → an LLM call with the agent's system prompt and a
pydantic JSON schema → `model_validate` → `post_process()` **grounding checks** (e.g. fundamentals are overwritten with tool
data, news URLs/timestamps must exist in the fetched items, technical entries must be within 5% of the last close, final
risk:reward is recomputed, portfolio actions must cover every holding). A failed check raises, and the orchestrator retries
with `validation_feedback` so the model can correct itself.

**Debate (agent 7):** each available specialist argues FOR/AGAINST per stock in parallel (own system prompt, own report) →
the Trading Specialist lists conflicts and tries to resolve them with evidence → unresolved conflicts go to round 2 (max 2) →
final synthesis. Unresolved conflicts lower confidence; missing agent reports cap confidence at 70%.

**Failure handling:** each agent runs with timeout + retries. A failed agent is flagged at the top of the report and the run
continues. Scalp selector falls back to the deterministic screen. If the Trading Specialist fails there are no picks and the
portfolio review is skipped (flagged).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # add ANTHROPIC_API_KEY (and optional Telegram / SMTP settings)
python -m pytest -q             # schema + pipeline tests
python main.py run --mock       # offline dry run with synthetic data (no keys, no network)
python main.py run              # real run
```

Edit `portfolio.csv` (`symbol,qty,avg_price`, plain symbols without exchange suffix) and `config.yaml`.

### Configuration

- `config.yaml` — market (`NSE`, `US`, or add your own block under `markets:`), universe file, sector map, pipeline sizes,
  retries/timeouts, portfolio concentration limits, `manual_events` (RBI policy dates etc.), schedule, notifications.
- `.env` — secrets and overrides: `ANTHROPIC_API_KEY`, `LLM_MODEL`, `PRICE_PROVIDER`, `FUNDAMENTALS_PROVIDER`,
  `NEWS_PROVIDER`, `CALENDAR_PROVIDER`, `SENTIMENT_PROVIDER`, `TELEGRAM_*`, `SMTP_*`/`EMAIL_*`.
- Switch market: `python main.py --market US run`.

### Swapping data providers

Interfaces live in `trading_research/tools/base.py` (`PriceProvider`, `FundamentalsProvider`, `NewsProvider`,
`CalendarProvider`, `SentimentProvider`). Implement one, return `ToolResult.ok(...)` / `ToolResult.unavailable(...)`,
and register it by name in `tools/registry.py`. Built-ins: `yfinance` (prices, fundamentals, calendar, sentiment, news),
`google_rss` (news, no key), `mock`. Results are cached on disk (`.cache/`, TTL in config); failures are never cached.

**Known data gaps** (reported as `unavailable`, by design): FII/DII flows and put-call ratio (no free reliable API —
plug a provider in `YFSentiment`/a new `SentimentProvider`), ROCE and peer P/E (not in Yahoo), true promoter holding
(Yahoo's insider holding is used as a labelled proxy), intraday VWAP (only a 20-day volume-weighted price from daily bars,
labelled `vwap20`), bid/ask spread outside market hours, board meetings/splits (add via `manual_events`). The F&O expiry
weekday is a config setting — **verify against current exchange circulars**.

## Output and audit trail

Each run writes `runs/<YYYY-MM-DD>/<HHMMSS>/`:

```
report.md  report.json  run_meta.json
<agent>.input.json  <agent>.output.json  <agent>.error_attemptN.json
llm_calls/NNN_<task>.json        # every raw LLM request/response incl. debate calls
```

The report contains: market summary, 10-pick table, per-pick reasons/risks, agent score matrix, debate summary and
conflicts, portfolio actions with sector exposure and warnings, upcoming events (with sources), news highlights (links +
timestamps), agent status. See `examples/dry_run/` for a sample (synthetic data).

## Paper-trade log / backtest

Every run appends its picks to `data/paper_trades.jsonl`. `python main.py evaluate` scores open suggestions against daily
bars and prints win rate / average P&L by direction. Assumptions (conservative, daily bars only): entry fills if the day's
range touches the entry zone; stop assumed hit first when stop and target fall in the same bar; gaps through the stop exit
at the open; exit fully at target 1; horizon = `holding_period_days`; no costs or slippage. Mock-run rows are ignored in
statistics. This is a sanity-check log, not a rigorous backtest.

## Scheduling

- **GitHub Actions:** `.github/workflows/research.yml` runs Sun/Wed/Fri 15:30 UTC (21:00 IST) — add repo secrets
  (`ANTHROPIC_API_KEY`, optional Telegram/SMTP). Reports are uploaded as artifacts; the paper-trade log is kept via the Actions cache.
- **cron:** `30 19 * * 0,3,5 cd /path/to/Secret_School && .venv/bin/python main.py run >> cron.log 2>&1`
- **Built-in:** `python main.py schedule` (APScheduler, times from `config.yaml`).

Notifications: `python main.py run --telegram` and/or `--email` (or set `notify.telegram/email: true`).

## Layout

```
main.py  config.yaml  portfolio.csv  .env.example  requirements.txt
universe/{nse,us}.txt      examples/dry_run/       .github/workflows/research.yml
trading_research/
  config.py schemas.py state.py llm.py mock_llm.py orchestrator.py report.py
  runlog.py cache.py notify.py paper_trade.py
  tools/   base.py registry.py yfinance_tools.py news_rss.py mock.py indicators.py
  agents/  base.py scalp_selector.py fundamental.py sentiment.py technical.py news.py
           calendar.py trading_specialist.py portfolio_review.py
tests/     test_schemas.py test_orchestrator.py test_paper_trade.py test_indicators.py
```

## Limitations

LLM output is only as good as the data and can still be wrong even after grounding checks; the universe lists are static
(edit them); Yahoo data is delayed/unofficial; the scalp selector works from daily bars, not tick/intraday data. Use as a
research aid and apply your own judgement and risk limits.
