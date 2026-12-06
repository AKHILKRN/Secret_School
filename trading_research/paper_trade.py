"""Paper-trade log: record every suggestion, later score it against actual daily bars.

Conservative assumptions (documented in README): daily bars only; entry fills if the bar's range touches the entry zone
(at the zone price nearest the open); if stop and target are both inside one bar, the STOP is assumed hit first;
gaps through the stop exit at the open; exit fully at target 1; no costs/slippage.
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from .schemas import ResearchReport


def record(report: ResearchReport, path: Path, holding_days: int) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    run_date = report.generated_at[:10]
    with path.open("a") as f:
        for p in report.picks:
            f.write(json.dumps({"run_id": report.run_id, "date": run_date, "market": report.market, "mock": report.mock_data,
                                "symbol": p.symbol, "direction": p.direction.value, "entry_low": p.entry_low, "entry_high": p.entry_high,
                                "stop_loss": p.stop_loss, "targets": p.targets, "confidence_pct": p.confidence_pct,
                                "horizon_days": holding_days, "status": "OPEN"}) + "\n")
    return len(report.picks)


def evaluate_pick(t: dict, bars: pd.DataFrame) -> dict:
    """bars: daily OHLC strictly AFTER the run date. Returns {status, entry_fill, exit, pnl_pct, bars_used}."""
    long = t["direction"] == "ACCUMULATE"
    horizon_end = pd.Timestamp(date.fromisoformat(t["date"]) + timedelta(days=t["horizon_days"]))
    window = bars[bars.index <= horizon_end]
    fill: Optional[float] = None
    last_close = None
    for ts, b in window.iterrows():
        o, h, l, c = float(b["Open"]), float(b["High"]), float(b["Low"]), float(b["Close"])
        last_close = c
        if fill is None:
            if l <= t["entry_high"] and h >= t["entry_low"]:
                fill = min(max(o, t["entry_low"]), t["entry_high"])
            else:
                continue
        stop, t1 = t["stop_loss"], t["targets"][0]
        stop_hit = (l <= stop) if long else (h >= stop)
        tgt_hit = (h >= t1) if long else (l <= t1)
        if stop_hit:  # stop wins ties (conservative)
            ex = min(o, stop) if long else max(o, stop)
            return _done("STOPPED", fill, ex, long)
        if tgt_hit:
            return _done("TARGET_HIT", fill, t1, long)
    horizon_passed = len(window) > 0 and window.index[-1] >= horizon_end - timedelta(days=2) or \
        (len(bars) and bars.index[-1] > horizon_end)
    if fill is None:
        return {"status": "NOT_TRIGGERED" if horizon_passed else "OPEN"}
    if horizon_passed and last_close is not None:
        return _done("EXPIRED", fill, last_close, long)
    return {"status": "OPEN", "entry_fill": fill}


def _done(status: str, fill: float, exit_px: float, long: bool) -> dict:
    pnl = (exit_px / fill - 1) * 100 * (1 if long else -1)
    return {"status": status, "entry_fill": round(fill, 2), "exit": round(exit_px, 2), "pnl_pct": round(pnl, 2)}


def evaluate_all(path: Path, get_bars: Callable[[str, date], Optional[pd.DataFrame]], include_mock: bool = False) -> dict:
    if not path.exists():
        return {"trades": 0}
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    for t in rows:
        if t["status"] != "OPEN" or (t.get("mock") and not include_mock):
            continue
        bars = get_bars(t["symbol"], date.fromisoformat(t["date"]))
        if bars is None or bars.empty:
            continue
        t.update(evaluate_pick(t, bars[bars.index > pd.Timestamp(t["date"])]))
    path.write_text("".join(json.dumps(t) + "\n" for t in rows))
    return summarize(rows)


def summarize(rows: list[dict]) -> dict:
    real = [r for r in rows if not r.get("mock")]
    closed = [r for r in real if r["status"] in ("STOPPED", "TARGET_HIT", "EXPIRED")]
    wins = [r for r in closed if r["pnl_pct"] > 0]
    by_dir = {}
    for d in ("ACCUMULATE", "SHORT"):
        c = [r for r in closed if r["direction"] == d]
        by_dir[d] = {"n": len(c), "avg_pnl_pct": round(sum(r["pnl_pct"] for r in c) / len(c), 2) if c else None}
    return {"suggestions": len(real), "open": sum(r["status"] == "OPEN" for r in real),
            "not_triggered": sum(r["status"] == "NOT_TRIGGERED" for r in real), "closed": len(closed),
            "win_rate_pct": round(len(wins) / len(closed) * 100, 1) if closed else None,
            "avg_pnl_pct": round(sum(r["pnl_pct"] for r in closed) / len(closed), 2) if closed else None,
            "by_direction": by_dir, "mock_rows_ignored": len(rows) - len(real)}
