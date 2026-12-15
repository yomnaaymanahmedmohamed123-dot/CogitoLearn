"""Tests for Feature 3: ReviewSessionBuilder."""

from datetime import UTC, datetime, timedelta

import pytest
from _bootstrap import ensure_service4_on_path

ensure_service4_on_path()

from common.contracts import StudentConceptMastery
from review_session_builder import ReviewSessionBuilder

NOW = datetime(2026, 12, 11, 9, 0, tzinfo=UTC)


def _state(cid, mastery=0.4, stability=2.0, difficulty=5.0, overdue_days=0):
    return StudentConceptMastery(
        student_id="s1",
        concept_id=cid,
        bkt_p_mastery=mastery,
        fsrs_stability=stability,
        fsrs_difficulty=difficulty,
        next_review_due=(NOW - timedelta(days=overdue_days)).isoformat(),
    )


@pytest.fixture
def builder():
    return ReviewSessionBuilder()


def test_only_due_concepts_are_candidates(builder):
    states = [
        _state("due_now", overdue_days=0),
        _state("overdue", overdue_days=3),
        StudentConceptMastery(  # due in the future -> excluded
            student_id="s1",
            concept_id="future",
            next_review_due=(NOW + timedelta(days=5)).isoformat(),
        ),
        StudentConceptMastery(student_id="s1", concept_id="never_reviewed"),
    ]
    session = builder.build("s1", states, budget_minutes=30, now=NOW)
    ids = {i.concept_id for i in session.items}
    assert session.due_total == 3
    assert ids == {"due_now", "overdue", "never_reviewed"}


def test_budget_is_respected_and_rest_deferred(builder):
    states = [_state(f"c{i}", overdue_days=i) for i in range(10)]
    session = builder.build("s1", states, budget_minutes=5, now=NOW)
    assert session.total_estimated_minutes <= 5.0
    assert not session.over_budget
    assert len(session.items) + len(session.deferred) == 10
    assert session.deferred  # 10 items cannot fit in 5 minutes
    for d in session.deferred:
        assert d.suggested_date > NOW.date().isoformat()


def test_most_forgotten_and_weakest_comes_first(builder):
    states = [
        _state("fresh_strong", mastery=0.95, stability=30.0, overdue_days=0),
        _state("stale_weak", mastery=0.15, stability=0.5, overdue_days=20),
    ]
    session = builder.build("s1", states, budget_minutes=30, now=NOW)
    assert session.items[0].concept_id == "stale_weak"
    assert session.items[0].priority > session.items[1].priority
    assert session.items[0].retrievability_now < session.items[1].retrievability_now


def test_misconception_risk_raises_priority(builder):
    states = [_state("plain"), _state("risky")]
    session = builder.build(
        "s1",
        states,
        budget_minutes=30,
        now=NOW,
        misconception_risk={"risky": 0.9},
    )
    assert session.items[0].concept_id == "risky"
    assert "مفهوم خاطئ" in session.items[0].reason_ar


def test_harder_cards_take_longer(builder):
    states = [_state("easy", difficulty=1.0), _state("hard", difficulty=10.0)]
    session = builder.build("s1", states, budget_minutes=30, now=NOW)
    secs = {i.concept_id: i.estimated_seconds for i in session.items}
    assert secs["hard"] > secs["easy"]


def test_single_item_over_budget_still_scheduled(builder):
    session = builder.build(
        "s1", [_state("only", difficulty=10.0)], budget_minutes=1, now=NOW
    )
    assert len(session.items) == 1
    assert session.over_budget is True


def test_deferred_spread_over_multiple_days(builder):
    states = [_state(f"c{i}", difficulty=10.0) for i in range(12)]
    session = builder.build("s1", states, budget_minutes=3, now=NOW)
    dates = [d.suggested_date for d in session.deferred]
    assert len(set(dates)) >= 2  # not all dumped on tomorrow
    assert dates == sorted(dates)  # chronological


def test_interleaving_avoids_adjacent_duplicates(builder):
    states = [
        _state("dup", overdue_days=10),
        _state("dup", overdue_days=9),
        _state("other", overdue_days=0),
    ]
    session = builder.build("s1", states, budget_minutes=30, now=NOW)
    ids = [i.concept_id for i in session.items]
    assert ids[0] != ids[1] or ids[1] != ids[2]


def test_forecast_and_retention_gain_reported(builder):
    states = [_state(f"c{i}", overdue_days=i) for i in range(4)]
    session = builder.build("s1", states, budget_minutes=30, now=NOW)
    assert session.forecast_next_7_days >= session.due_total
    assert 0.0 < session.expected_retention_gain < 1.0


def test_apply_results_closes_the_loop(builder):
    states = {"c1": _state("c1", mastery=0.4, stability=2.0, overdue_days=2)}
    updated = builder.apply_results(states, {"c1": 3}, now=NOW)  # Good
    u = updated["c1"]
    assert u.bkt_p_mastery > 0.4  # BKT moved up
    assert u.fsrs_stability > 2.0  # FSRS-5 grew stability
    assert datetime.fromisoformat(u.next_review_due) > NOW

    lapsed = builder.apply_results(states, {"c1": 1}, now=NOW)  # Again
    assert lapsed["c1"].bkt_p_mastery < u.bkt_p_mastery
    assert lapsed["c1"].fsrs_stability < u.fsrs_stability


def test_apply_results_unknown_concept_raises(builder):
    with pytest.raises(KeyError):
        builder.apply_results({}, {"nope": 3}, now=NOW)


def test_invalid_budget_raises(builder):
    with pytest.raises(ValueError):
        builder.build("s1", [_state("c1")], budget_minutes=0, now=NOW)
