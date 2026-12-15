"""
Integration tests: the three features working through the ORIGINAL
PedagogyCoordinator and its engines, with no repository modification.
"""

from datetime import UTC, datetime, timedelta

from _bootstrap import ensure_service4_on_path

ensure_service4_on_path()

from adaptive_question_planner import AdaptiveQuestionPlanner
from common.contracts import ConceptType, EvidenceSpan, PKGConcept
from pedagogy_coordinator import PedagogyCoordinator
from review_session_builder import ReviewSessionBuilder
from text_misconception_detector import TextMisconceptionDetector


def _concept(cid="c_attention"):
    return PKGConcept(
        concept_id=cid,
        course_id="nlp_101",
        name_ar="آلية الانتباه",
        name_en="Attention Mechanism",
        concept_type=ConceptType.DEFINITION,
    )


def _span():
    return EvidenceSpan(
        span_id="sp_1",
        lecture_id="lec_1",
        content_text="آلية الانتباه تزن أهمية الكلمات.",
    )


def test_planned_questions_flow_through_coordinator():
    coordinator = PedagogyCoordinator()
    state = coordinator.get_student_mastery("s1", "c_attention")
    state = state.model_copy(
        update={
            "bkt_p_mastery": 0.3,
            "diagnosed_misconceptions": ["MISC_STOCHASTIC_CONFUSION"],
        }
    )
    plan = AdaptiveQuestionPlanner().plan(
        state, _concept(), [_span()], num_questions=3, seed=3
    )
    assert plan.targeted_misconceptions == ["MISC_STOCHASTIC_CONFUSION"]

    q = plan.questions[0]
    wrong = next(
        o for o in q.options if o.misconception_id == "MISC_STOCHASTIC_CONFUSION"
    )
    feedback = coordinator.process_mcq_response("s1", q, wrong.option_id)
    assert feedback.is_correct is False
    assert feedback.misconception_id == "MISC_STOCHASTIC_CONFUSION"
    assert feedback.updated_mastery != feedback.previous_mastery
    assert feedback.next_review_due is not None
    # The coordinator's own diagnoser recorded the error.
    patterns = coordinator.diagnoser.get_error_patterns("s1")
    assert "MISC_STOCHASTIC_CONFUSION" in patterns["c_attention"]


def test_text_hits_appear_in_unified_report():
    coordinator = PedagogyCoordinator()
    coordinator.get_student_mastery("s1", "c_attention")
    detector = TextMisconceptionDetector()
    hits = detector.detect(
        "الناتج ثابت دائمًا ولا يتغير مهما تغيرت المدخلات، وهو عشوائي بالكامل."
    )
    detector.record_into(coordinator.diagnoser, "s1", "c_attention", hits)
    report = coordinator.get_unified_student_report("s1")
    reported = {d.misconception_id for d in report.top_misconceptions}
    assert "MISC_INVARIANCE_FALLACY" in reported
    assert "MISC_STOCHASTIC_CONFUSION" in reported


def test_review_session_from_coordinator_profile():
    coordinator = PedagogyCoordinator()
    now = datetime.now(UTC)
    # Seed three tracked concepts, all due (one heavily overdue).
    for i, cid in enumerate(["c_a", "c_b", "c_c"]):
        state = coordinator.get_student_mastery("s1", cid)
        coordinator.state_store.update_state(
            state.model_copy(
                update={
                    "bkt_p_mastery": 0.3 + 0.2 * i,
                    "fsrs_stability": 1.5 + i,
                    "next_review_due": (now - timedelta(days=5 * i)).isoformat(),
                }
            )
        )
    profile = coordinator.state_store.get_student_profile("s1")
    risk = {
        d.concept_id: d.risk_score for d in coordinator.diagnoser.diagnose_student("s1")
    }
    session = ReviewSessionBuilder().build(
        "s1", profile, budget_minutes=10, now=now, misconception_risk=risk
    )
    assert session.due_total == 3
    assert len(session.items) == 3
    # Write the results back into the coordinator's store.
    updated = ReviewSessionBuilder().apply_results(
        {s.concept_id: s for s in profile},
        {item.concept_id: 3 for item in session.items},
        now=now,
    )
    for state in updated.values():
        coordinator.state_store.update_state(state)
    dashboard = coordinator.get_student_dashboard("s1")
    assert dashboard.total_concepts_tracked == 3
    assert dashboard.average_mastery > 0.5  # all three Good recalls lifted it
