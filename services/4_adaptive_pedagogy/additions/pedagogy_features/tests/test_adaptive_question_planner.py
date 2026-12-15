"""Tests for Feature 1: AdaptiveQuestionPlanner."""

import pytest
from _bootstrap import ensure_service4_on_path

ensure_service4_on_path()

from adaptive_question_planner import (
    AdaptiveQuestionPlanner,
    allocate_counts,
)
from common.contracts import (
    BloomLevel,
    ConceptType,
    EvidenceSpan,
    MCQQuestion,
    PKGConcept,
    StudentConceptMastery,
)


def _concept():
    return PKGConcept(
        concept_id="c_attention",
        course_id="nlp_101",
        name_ar="آلية الانتباه",
        name_en="Attention Mechanism",
        concept_type=ConceptType.DEFINITION,
        base_difficulty=0.6,
    )


def _span():
    return EvidenceSpan(
        span_id="sp_1",
        lecture_id="lec_1",
        content_text="آلية الانتباه تزن أهمية كل كلمة بالنسبة لباقي الكلمات.",
    )


def _state(mastery, misconceptions=None):
    return StudentConceptMastery(
        student_id="s1",
        concept_id="c_attention",
        bkt_p_mastery=mastery,
        diagnosed_misconceptions=misconceptions or [],
    )


@pytest.fixture
def planner():
    return AdaptiveQuestionPlanner()


def test_beginner_gets_low_bloom_levels(planner):
    plan = planner.plan(_state(0.15), _concept(), [_span()], num_questions=5)
    assert set(plan.bloom_allocation) <= {"REMEMBER", "UNDERSTAND"}
    assert sum(plan.bloom_allocation.values()) == 5
    assert len(plan.questions) == 5
    assert plan.mastery_class == "UNLEARNED"


def test_mastered_student_gets_high_bloom_levels(planner):
    plan = planner.plan(_state(0.97), _concept(), [_span()], num_questions=5)
    assert set(plan.bloom_allocation) <= {"ANALYZE", "EVALUATE"}
    assert plan.bloom_allocation["EVALUATE"] >= plan.bloom_allocation["ANALYZE"]
    assert plan.mastery_class == "MASTERED"


def test_mid_mastery_mixes_apply_and_analyze(planner):
    plan = planner.plan(_state(0.65), _concept(), [_span()], num_questions=10)
    assert plan.bloom_allocation["APPLY"] == 4
    assert plan.bloom_allocation["ANALYZE"] == 4
    assert plan.bloom_allocation["UNDERSTAND"] == 2


def test_theta_shifts_allocation_up_and_down(planner):
    base = planner.bloom_weights(0.65, theta=0.0)
    strong = planner.bloom_weights(0.65, theta=1.5)
    weak = planner.bloom_weights(0.65, theta=-1.5)
    assert BloomLevel.EVALUATE in strong and BloomLevel.EVALUATE not in base
    assert BloomLevel.REMEMBER in weak and BloomLevel.REMEMBER not in base
    # Small theta must not shift anything.
    assert planner.bloom_weights(0.65, theta=0.9) == base


def test_recommend_single_level_rises_with_mastery(planner):
    levels = [planner.recommend_single_level(m) for m in (0.1, 0.4, 0.65, 0.85, 0.97)]
    order = list(BloomLevel)
    indices = [order.index(lvl) for lvl in levels]
    assert indices == sorted(indices)
    assert levels[0] == BloomLevel.REMEMBER
    assert levels[-1] == BloomLevel.EVALUATE


def test_questions_are_valid_contracts_with_one_correct(planner):
    plan = planner.plan(_state(0.65), _concept(), [_span()], num_questions=6)
    for q in plan.questions:
        assert isinstance(q, MCQQuestion)
        assert q.concept_id == "c_attention"
        assert len(q.options) == 4
        assert sum(1 for o in q.options if o.is_correct) == 1
        assert q.grounding_span_ids == ["sp_1"]


def test_option_shuffle_is_deterministic_and_moves_correct(planner):
    plan_a = planner.plan(_state(0.65), _concept(), [_span()], num_questions=10, seed=7)
    plan_b = planner.plan(_state(0.65), _concept(), [_span()], num_questions=10, seed=7)
    idx_a = [
        next(i for i, o in enumerate(q.options) if o.is_correct)
        for q in plan_a.questions
    ]
    idx_b = [
        next(i for i, o in enumerate(q.options) if o.is_correct)
        for q in plan_b.questions
    ]
    assert idx_a == idx_b  # reproducible
    assert any(i != 0 for i in idx_a)  # not always first (the leak)


def test_diagnosed_misconceptions_are_targeted(planner):
    state = _state(0.4, misconceptions=["MISC_INVARIANCE_FALLACY"])
    plan = planner.plan(state, _concept(), [_span()], num_questions=4)
    assert plan.targeted_misconceptions == ["MISC_INVARIANCE_FALLACY"]
    assert any("MISC_INVARIANCE_FALLACY" in r for r in plan.rationale_ar)


def test_predicted_probability_and_expected_gain(planner):
    low = planner.plan(_state(0.15), _concept(), [_span()], num_questions=2)
    high = planner.plan(_state(0.9), _concept(), [_span()], num_questions=2)
    assert 0.0 < low.predicted_p_correct < high.predicted_p_correct < 1.0
    # BKT transition term guarantees non-negative expected gain.
    assert low.expected_mastery_gain >= 0.0
    assert high.expected_mastery_gain >= 0.0


def test_allocate_counts_largest_remainder():
    weights = {BloomLevel.REMEMBER: 0.6, BloomLevel.UNDERSTAND: 0.4}
    assert allocate_counts(weights, 5) == {
        BloomLevel.REMEMBER: 3,
        BloomLevel.UNDERSTAND: 2,
    }
    assert allocate_counts(weights, 1) == {BloomLevel.REMEMBER: 1}
    with pytest.raises(ValueError):
        allocate_counts(weights, 0)


def test_invalid_inputs_raise(planner):
    with pytest.raises(ValueError):
        planner.bloom_weights(1.5)
    other = StudentConceptMastery(student_id="s1", concept_id="c_other")
    with pytest.raises(ValueError):
        planner.plan(other, _concept(), [_span()])
