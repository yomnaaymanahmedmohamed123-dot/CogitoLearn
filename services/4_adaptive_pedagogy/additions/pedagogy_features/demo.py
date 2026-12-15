"""
End-to-end demo of the three CogitoLearn paper features.
Run with the project venv from anywhere:
    ~/workspace/cogitolearn_v2/.venv/bin/python demo.py
"""

from datetime import UTC, datetime, timedelta

from _bootstrap import ensure_service4_on_path

ensure_service4_on_path()

from adaptive_question_planner import AdaptiveQuestionPlanner
from common.contracts import (
    ConceptType,
    EvidenceSpan,
    PKGConcept,
    StudentConceptMastery,
)
from pedagogy_coordinator import PedagogyCoordinator
from review_session_builder import ReviewSessionBuilder
from text_misconception_detector import TextMisconceptionDetector


def main() -> None:
    """Demo: plan questions, build a review session, detect misconceptions."""
    now = datetime.now(UTC)
    concept = PKGConcept(
        concept_id="c_attention",
        course_id="nlp_101",
        name_ar="آلية الانتباه",
        name_en="Attention Mechanism",
        concept_type=ConceptType.DEFINITION,
        base_difficulty=0.6,
    )
    span = EvidenceSpan(
        span_id="sp_1",
        lecture_id="lec_1",
        content_text="آلية الانتباه تزن أهمية كل كلمة بالنسبة لباقي الكلمات.",
    )
    coordinator = PedagogyCoordinator()

    # --- Feature 1: adaptive Bloom plan for a weak student -----------------
    state = StudentConceptMastery(
        student_id="s1",
        concept_id="c_attention",
        bkt_p_mastery=0.25,
        diagnosed_misconceptions=["MISC_INVARIANCE_FALLACY"],
    )
    plan = AdaptiveQuestionPlanner().plan(
        state, concept, [span], num_questions=5, theta=-0.4, seed=7
    )
    print("== Feature 1: AdaptiveQuestionPlanner ==")
    print(
        "mastery",
        plan.mastery_before,
        plan.mastery_class,
        "| allocation",
        plan.bloom_allocation,
        "| P(correct)",
        plan.predicted_p_correct,
        "| expected gain",
        plan.expected_mastery_gain,
    )
    print("targeted misconceptions:", plan.targeted_misconceptions)
    for q in plan.questions:
        correct_idx = next(i for i, o in enumerate(q.options) if o.is_correct)
        print(
            f"  [{q.bloom_level.value}] correct option index={correct_idx} :: {q.stem}"
        )

    # Feed a wrong targeted answer back through the ORIGINAL coordinator.
    q0 = plan.questions[0]
    wrong = next(
        o for o in q0.options if o.misconception_id == "MISC_INVARIANCE_FALLACY"
    )
    feedback = coordinator.process_mcq_response("s1", q0, wrong.option_id)
    print(
        "coordinator feedback:",
        feedback.is_correct,
        feedback.previous_mastery,
        "->",
        feedback.updated_mastery,
        "| misconception:",
        feedback.misconception_id,
    )

    # --- Feature 2: free-text misconception detection ----------------------
    detector = TextMisconceptionDetector()
    answer = (
        "أرى أن آلية الانتباه مجرد إجراء شكلي، فالناتج ثابت دائمًا "
        "ولا يتغير مهما تغيرت المدخلات، وهي عشوائي بالكامل."
    )
    hits = detector.detect(answer)
    print("\n== Feature 2: TextMisconceptionDetector ==")
    for h in hits:
        print(
            f"  {h.misconception_id} conf={h.confidence} risk={h.risk_score} "
            f"cues={h.matched_cues}"
        )
    refuted = detector.detect("ليس صحيحًا أن الناتج ثابت دائمًا؛ بل يتغير مع المدخلات.")
    print(
        "refutation correctly yields no invariance hit:",
        all(h.misconception_id != "MISC_INVARIANCE_FALLACY" for h in refuted),
    )
    detector.record_into(coordinator.diagnoser, "s1", "c_attention", hits)
    print(
        "diagnoser now sees:",
        [
            (d.misconception_id, d.occurrences, d.confidence)
            for d in coordinator.diagnoser.diagnose_student("s1")
        ],
    )

    # --- Feature 3: time-budgeted FSRS review session ----------------------
    states = [
        StudentConceptMastery(
            student_id="s1",
            concept_id=f"c{i}",
            bkt_p_mastery=0.2 + 0.1 * i,
            fsrs_stability=1.0 + i,
            fsrs_difficulty=4.0 + (i % 5),
            next_review_due=(now - timedelta(days=i)).isoformat(),
        )
        for i in range(8)
    ]
    builder = ReviewSessionBuilder()
    session = builder.build(
        "s1",
        states,
        budget_minutes=5,
        now=now,
        misconception_risk={"c0": 0.8, "c1": 0.5},
    )
    print("\n== Feature 3: ReviewSessionBuilder (5-minute budget) ==")
    print(
        f"due={session.due_total} selected={len(session.items)} "
        f"deferred={len(session.deferred)} "
        f"minutes={session.total_estimated_minutes}/{session.budget_minutes} "
        f"forecast7d={session.forecast_next_7_days}"
    )
    for item in session.items:
        print(
            f"  {item.concept_id} priority={item.priority} R={item.retrievability_now} "
            f"{item.estimated_seconds}s :: {item.reason_ar}"
        )
    for d in session.deferred:
        print(f"  deferred {d.concept_id} -> {d.suggested_date}")
    updated = builder.apply_results(
        {s.concept_id: s for s in states},
        {session.items[0].concept_id: 3},
        now=now,
    )
    u = next(iter(updated.values()))
    print(
        "after Good rating:",
        u.concept_id,
        "mastery",
        u.bkt_p_mastery,
        "stability",
        u.fsrs_stability,
        "next due",
        u.next_review_due,
    )


if __name__ == "__main__":
    main()
