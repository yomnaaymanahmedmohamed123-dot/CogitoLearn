"""اختبارات Due Review Planner (add09). تشغيل: pytest -q في هذا المجلد."""

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from due_review_planner import (
    PlannerConfig,
    get_due_reviews,
    plan_session,
    retrievability,
)

NOW = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)


def state(
    concept_id,
    *,
    overdue_days=0.0,
    stability=2.0,
    difficulty=5.0,
    mastery=0.5,
    student_id="std1",
    **extra,
):
    due = (
        None
        if overdue_days is None
        else (NOW - timedelta(days=overdue_days)).isoformat()
    )
    return {
        "concept_id": concept_id,
        "student_id": student_id,
        "fsrs_stability": stability,
        "fsrs_difficulty": difficulty,
        "next_review_due": due,
        "bkt_p_mastery": mastery,
        **extra,
    }


# ---------------------------------------------------------------- الترتيب
def test_more_overdue_lower_retrievability_first():
    q = get_due_reviews(
        [state("fresh", overdue_days=0), state("stale", overdue_days=10)], now=NOW
    )
    assert [i.concept_id for i in q] == ["stale", "fresh"]
    assert q[0].retrievability < q[1].retrievability
    assert [i.rank for i in q] == [1, 2]


def test_overdue_is_relative_to_stability():
    # تأخير يومين لبطاقة S=1 أخطر بكثير منه لبطاقة S=60
    q = get_due_reviews(
        [
            state("stable", overdue_days=2, stability=60),
            state("fragile", overdue_days=2, stability=1),
        ],
        now=NOW,
    )
    assert q[0].concept_id == "fragile"


def test_critical_bucket_and_reasons():
    q = get_due_reviews([state("lost", overdue_days=20, stability=1)], now=NOW)
    assert q[0].bucket == "critical"
    assert q[0].retrievability < 0.70
    assert "retrievability_below_critical" in q[0].reasons


def test_low_mastery_and_high_difficulty_raise_priority():
    q = get_due_reviews(
        [state("known", mastery=0.95), state("unknown", mastery=0.10)], now=NOW
    )
    assert q[0].concept_id == "unknown"
    assert "low_bkt_mastery" in q[0].reasons
    q = get_due_reviews(
        [state("easy", difficulty=2), state("hard", difficulty=9)], now=NOW
    )
    assert q[0].concept_id == "hard"


def test_last_review_at_overrides_estimate():
    # مستحقّة اليوم شكليًا لكن آخر مراجعة فعلية قبل 90 يومًا => R منهار
    q = get_due_reviews(
        [
            state("normal", overdue_days=1),
            state(
                "forgotten",
                overdue_days=0,
                last_review_at=(NOW - timedelta(days=90)).isoformat(),
            ),
        ],
        now=NOW,
    )
    assert q[0].concept_id == "forgotten"
    assert q[0].bucket == "critical"


def test_deterministic_tie_break_by_concept_id():
    q = get_due_reviews([state("b_concept"), state("a_concept")], now=NOW)
    assert [i.concept_id for i in q] == ["a_concept", "b_concept"]
    assert q[0].score == q[1].score


def test_custom_weights_change_order():
    cfg = PlannerConfig(
        weight_risk=0, weight_overdue=0, weight_difficulty=1, weight_mastery_gap=0
    )
    q = get_due_reviews(
        [
            state("overdue_easy", overdue_days=30, difficulty=2),
            state("due_hard", overdue_days=0, difficulty=10),
        ],
        now=NOW,
        config=cfg,
    )
    assert q[0].concept_id == "due_hard"


# ---------------------------------------------------------------- الاستحقاق
def test_future_excluded_unless_upcoming_horizon():
    future = state("tomorrow", overdue_days=-1)
    assert get_due_reviews([future], now=NOW) == []
    q = get_due_reviews([future], now=NOW, include_upcoming_days=2)
    assert q[0].bucket == "upcoming" and q[0].overdue_days == pytest.approx(-1)


def test_new_card_due_with_fixed_score_after_critical():
    q = get_due_reviews(
        [
            state("brand_new", overdue_days=None),
            state("lost", overdue_days=20, stability=1),
        ],
        now=NOW,
    )
    assert [i.concept_id for i in q] == ["lost", "brand_new"]
    assert q[1].is_new and q[1].bucket == "new" and q[1].retrievability is None
    assert q[1].score == PlannerConfig().new_card_score


def test_invalid_due_date_treated_as_due_with_flag():
    bad = state("bad_date")
    bad["next_review_due"] = "not-a-date"
    q = get_due_reviews([bad], now=NOW)
    assert len(q) == 1
    assert "invalid_due_date_treated_as_due" in q[0].reasons


def test_naive_datetime_assumed_utc():
    naive = state("naive")
    naive["next_review_due"] = (NOW - timedelta(days=1)).replace(tzinfo=None)
    assert len(get_due_reviews([naive], now=NOW)) == 1


def test_object_states_and_student_filter():
    obj = SimpleNamespace(
        concept_id="obj",
        student_id="std2",
        fsrs_stability=2.0,
        fsrs_difficulty=5.0,
        next_review_due=NOW.isoformat(),
    )
    q = get_due_reviews([obj, state("mine")], now=NOW, student_id="std1")
    assert [i.concept_id for i in q] == ["mine"]
    q = get_due_reviews([obj], now=NOW)  # بلا bkt_p_mastery: لا ينهار
    assert q[0].concept_id == "obj" and q[0].state is obj


def test_dedupe_keeps_most_urgent_copy():
    states = [state("dup", overdue_days=0), state("dup", overdue_days=10)]
    q = get_due_reviews(states, now=NOW)
    assert len(q) == 1 and q[0].overdue_days == pytest.approx(10)
    assert len(get_due_reviews(states, now=NOW, dedupe=False)) == 2
    assert plan_session(states, now=NOW).summary["duplicates_dropped"] == 1


def test_inputs_not_mutated_and_empty_and_limit_zero():
    states = [state("a", overdue_days=3), state("b", overdue_days=None)]
    snapshot = [dict(s) for s in states]
    get_due_reviews(states, now=NOW)
    assert states == snapshot
    assert get_due_reviews([], now=NOW) == []
    assert get_due_reviews(states, now=NOW, limit=0) == []
    assert len(get_due_reviews(states, now=NOW, limit=1)) == 1


# ---------------------------------------------------------------- الجلسة
def test_plan_session_limits_new_cap_and_deferred_ranks():
    states = [state(f"due{i}", overdue_days=10 - i) for i in range(4)]
    states += [state(f"new{i}", overdue_days=None) for i in range(3)]
    # max_new سقف لا حصة: المستحقّ المتأخر يملأ الجلسة قبل أي جديد
    plan = plan_session(states, now=NOW, limit=4, max_new=1)
    assert len(plan.items) == 4 and plan.summary["new_in_session"] == 0
    plan = plan_session(states, now=NOW, limit=6, max_new=1)
    assert len(plan.items) == 5 and len(plan.deferred) == 2
    assert plan.summary["new_in_session"] == 1
    assert plan.summary["due_total"] == 7
    assert [i.rank for i in plan.deferred] == [6, 7]
    # المؤجَّل يحتفظ بترتيب الأولوية نفسه
    scores = [i.score for i in plan.items + plan.deferred]
    assert scores == sorted(scores, reverse=True)


def test_plan_session_time_budget_but_at_least_one():
    cfg = PlannerConfig(minutes_per_review=10)
    states = [state(f"c{i}", overdue_days=i) for i in range(5)]
    plan = plan_session(states, now=NOW, max_minutes=25, config=cfg)
    assert len(plan.items) == 2
    assert plan.summary["estimated_minutes"] == 20
    plan = plan_session(states, now=NOW, max_minutes=5, config=cfg)
    assert len(plan.items) == 1  # جلسة لا تتعطّل لأن بطاقة واحدة أطول من الميزانية


def test_plan_to_dict_is_json_serializable():
    plan = plan_session(
        [state("a", overdue_days=2), state("b", overdue_days=None)], now=NOW, limit=1
    )
    payload = json.loads(json.dumps(plan.to_dict()))
    assert payload["summary"]["buckets"] == {"overdue": 1, "new": 1}
    assert payload["items"][0]["concept_id"] == "a"


# ---------------------------------------------------------------- تحقق/معادلة
def test_retrievability_matches_fsrs_formula():
    assert retrievability(2.0, 0) == 1.0
    assert retrievability(0, 5) == 0.0
    assert retrievability(2.0, 18) == pytest.approx(0.5)  # t=9S => R=1/2
    assert retrievability(2.0, 5) > retrievability(2.0, 10)


def test_validation_errors():
    with pytest.raises(ValueError):
        PlannerConfig(desired_retention=1.0)
    with pytest.raises(ValueError):
        PlannerConfig(weight_risk=-1)
    with pytest.raises(ValueError):
        get_due_reviews([state("a")], now=NOW, limit=-1)
    with pytest.raises(ValueError):
        plan_session([state("a")], now=NOW, max_minutes=0)
    with pytest.raises(ValueError):
        get_due_reviews([{"student_id": "s"}], now=NOW)  # بلا concept_id
