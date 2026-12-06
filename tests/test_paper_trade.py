import pandas as pd

from trading_research import paper_trade as pt


def bars(rows, start="2026-03-03"):
    idx = pd.bdate_range(start, periods=len(rows))
    return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=idx)


LONG = dict(date="2026-03-02", direction="ACCUMULATE", entry_low=99, entry_high=101, stop_loss=95, targets=[108], horizon_days=7)


def test_target_hit():
    r = pt.evaluate_pick(LONG, bars([(100, 103, 99.5, 102), (102, 109, 101, 108)]))
    assert r["status"] == "TARGET_HIT" and r["pnl_pct"] == 8.0


def test_stop_hit_and_ties_go_to_stop():
    r = pt.evaluate_pick(LONG, bars([(100, 109, 94, 100)]))  # both stop and target in one bar
    assert r["status"] == "STOPPED" and r["pnl_pct"] < 0


def test_gap_through_stop_exits_at_open():
    r = pt.evaluate_pick(LONG, bars([(100, 101, 99.5, 100), (90, 91, 88, 89)]))
    assert r["status"] == "STOPPED" and r["exit"] == 90


def test_not_triggered_and_open():
    far = bars([(120, 125, 118, 121)] * 6)
    assert pt.evaluate_pick(LONG, far)["status"] == "NOT_TRIGGERED"
    assert pt.evaluate_pick(LONG, bars([(120, 125, 118, 121)]))["status"] == "OPEN"


def test_short_pnl_sign():
    t = dict(LONG, direction="SHORT", entry_low=99, entry_high=101, stop_loss=106, targets=[92])
    r = pt.evaluate_pick(t, bars([(100, 101, 99.5, 100), (95, 96, 91, 92)]))
    assert r["status"] == "TARGET_HIT" and r["pnl_pct"] > 0


def test_expired_marks_to_last_close():
    r = pt.evaluate_pick(LONG, bars([(100, 101, 99.5, 100)] + [(100, 102, 99, 101)] * 6))
    assert r["status"] == "EXPIRED" and r["exit"] == 101


def test_summary_ignores_mock():
    rows = [dict(mock=True, status="TARGET_HIT", pnl_pct=5, direction="SHORT"),
            dict(mock=False, status="STOPPED", pnl_pct=-2, direction="SHORT"),
            dict(mock=False, status="TARGET_HIT", pnl_pct=6, direction="ACCUMULATE")]
    s = pt.summarize(rows)
    assert s["closed"] == 2 and s["win_rate_pct"] == 50.0 and s["mock_rows_ignored"] == 1
