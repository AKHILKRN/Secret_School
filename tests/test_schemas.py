import pytest
from pydantic import ValidationError

from trading_research.schemas import (Bias, CalendarEvent, Direction, FinalPick, FundamentalView, NewsItem,
                                      PortfolioAction, ScalpCandidate, ScalpShortlist, SentimentReport,
                                      TechnicalView, TradingSpecialistReport)


def pick(**kw):
    base = dict(rank=1, symbol="TCS", direction="ACCUMULATE", entry_low=100, entry_high=101, stop_loss=96,
                targets=[108, 112], risk_reward=1.5, confidence_pct=60, key_reasons=["r"], key_risks=["k"])
    base.update(kw)
    return FinalPick(**base)


def test_valid_long_and_short():
    assert pick().direction is Direction.ACCUMULATE
    s = pick(direction="SHORT", stop_loss=106, targets=[92])
    assert s.entry_mid == 100.5


@pytest.mark.parametrize("kw", [
    dict(stop_loss=101),                       # long stop inside the entry zone
    dict(stop_loss=None),                      # stop-loss is mandatory
    dict(targets=[99]),                        # long target below entry
    dict(targets=[]),                          # must have a target
    dict(direction="SHORT"),                   # short with long levels
    dict(entry_low=102, entry_high=101),       # inverted zone
    dict(confidence_pct=120),
    dict(key_risks=[]),                        # risks are mandatory
    dict(direction="BUY"),                     # unknown direction
])
def test_pick_rejects_bad_input(kw):
    with pytest.raises(ValidationError):
        pick(**kw)


def test_risk_reward_is_computed_not_trusted():
    p = pick(risk_reward=99)
    assert p.computed_risk_reward() == pytest.approx(round((108 - 100.5) / 4.5, 2))


def test_specialist_report_limits():
    def rep(n, dup=False):
        picks = [pick(rank=i + 1, symbol="A" if dup else f"S{i}") for i in range(n)]
        return TradingSpecialistReport(picks=picks, debate=[], debate_summary="x")
    assert len(rep(10).picks) == 10
    with pytest.raises(ValidationError):
        rep(11)
    with pytest.raises(ValidationError):
        rep(0)
    with pytest.raises(ValidationError):
        rep(2, dup=True)


def test_scores_bounded_and_nullable():
    assert FundamentalView(symbol="X", score=None, summary="unavailable").score is None
    with pytest.raises(ValidationError):
        FundamentalView(symbol="X", score=11, summary="s")
    with pytest.raises(ValidationError):
        ScalpCandidate(symbol="X", setup="s", reasons=["r"], scalp_score=-1)
    with pytest.raises(ValidationError):
        ScalpCandidate(symbol="X", setup="s", reasons=[], scalp_score=5)  # reasons required


def test_technical_level_coherence():
    TechnicalView(symbol="X", bias="LONG", entry=100, stop_loss=95, targets=[110], summary="s")
    TechnicalView(symbol="X", bias="NEUTRAL", summary="no trade")  # levels optional when neutral
    with pytest.raises(ValidationError):
        TechnicalView(symbol="X", bias="LONG", entry=100, stop_loss=105, targets=[110], summary="s")
    with pytest.raises(ValidationError):
        TechnicalView(symbol="X", bias=Bias.SHORT, entry=100, stop_loss=105, targets=[110], summary="s")


def test_sentiment_requires_mood_enum():
    with pytest.raises(ValidationError):
        SentimentReport(market_mood="MEH", market_score=5, index_trend="x", stocks=[])


def test_news_and_calendar_enums():
    NewsItem(symbol="X", headline="h", summary="s", impact="POSITIVE", url="u", published_at="2026-01-01T00:00")
    with pytest.raises(ValidationError):
        NewsItem(symbol="X", headline="h", summary="s", impact="GREAT", url="u", published_at="t")
    with pytest.raises(ValidationError):
        CalendarEvent(date="2026-01-01", type="PARTY", description="d")


def test_portfolio_action_enum():
    PortfolioAction(symbol="X", action="REDUCE", reason="r", suggested_qty_change=-5)
    with pytest.raises(ValidationError):
        PortfolioAction(symbol="X", action="SELL_EVERYTHING", reason="r")


def test_shortlist_needs_candidates():
    with pytest.raises(ValidationError):
        ScalpShortlist(candidates=[], universe_size=10)
