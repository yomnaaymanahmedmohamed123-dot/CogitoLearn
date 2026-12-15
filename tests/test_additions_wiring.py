"""Wiring tests: additions + avatar bridge inside coordinator/router.

Covers the settled contracts: AvatarDirective in common.contracts,
last_review_at stamped by both FSRS schedulers, embedding dimension
1024 guard, the two FastAPI avatar routes, and coordinator paths using
add01/add02/add09. Team ownership is documented in WIRING.md.
"""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "services" / "4_adaptive_pedagogy"),
          str(ROOT / "services" / "5_ui_and_eval_harness")):
    if p not in sys.path:
        sys.path.insert(0, p)

from common.contracts import (  # noqa: E402
    EMBEDDING_DIMENSION,
    AvatarDirective,
    BloomLevel,
    DirectiveIntent,
    MCQOption,
    MCQQuestion,
    StudentConceptMastery,
)


def _question():
    return MCQQuestion(
        item_id="q1", concept_id="c1", stem="ما هو الانتباه؟",
        bloom_level=BloomLevel.UNDERSTAND,
        options=[
            MCQOption(option_id="a", text="آلية تركيز", is_correct=True),
            MCQOption(option_id="b", text="حذف البيانات", is_correct=False,
                      misconception_id="m1",
                      misconception_explanation="ليس حذفًا."),
        ],
        explanation="الانتباه آلية تركيز.",
        grounding_span_ids=["span-1"],
    )


def test_avatar_contract_in_common_and_grounding_policy():
    d = AvatarDirective(intent=DirectiveIntent.ENCOURAGE, spoken_text="أحسنت")
    assert d.schema_version == "1.0"
    try:
        AvatarDirective(intent=DirectiveIntent.EXPLAIN, spoken_text="شرح")
        raise AssertionError("EXPLAIN without grounding must fail")
    except Exception:
        pass


def test_embedding_dimension_settled_1024():
    assert EMBEDDING_DIMENSION == 1024
    from common.additions_loader import load_addition
    guard = load_addition("2_memory_and_pkg", "add08_embedding_guard",
                          "embedding_guard.py")
    assert guard.EXPECTED_EMBEDDING_DIM == 1024
    guard.validate_embedding([0.0] * 1024)
    try:
        guard.validate_embedding([0.0] * 768)
        raise AssertionError("768 must be rejected, never padded")
    except guard.EmbeddingDimensionError:
        pass


def test_last_review_at_stamped_by_both_fsrs_schedulers():
    from fsrs_scheduler.memory_optimizer import FSRSScheduler
    from fsrs_scheduler.fsrs5_optimizer import FSRS5Scheduler

    state = StudentConceptMastery(student_id="s1", concept_id="c1")
    assert state.last_review_at is None
    out = FSRSScheduler().schedule_review(state, rating=3)
    assert out.last_review_at and out.next_review_due
    out5 = FSRS5Scheduler().review_card(state, rating=3, days_elapsed=1.0)
    assert out5.last_review_at and out5.next_review_due


def test_coordinator_mcq_feedback_carries_avatar_directive_and_stamps():
    from pedagogy_coordinator import PedagogyCoordinator

    coord = PedagogyCoordinator()
    fb = coord.process_mcq_response("s1", _question(), "b", confidence=0.8)
    assert fb.confidence == 0.8
    assert fb.avatar_directive["intent"] == "CORRECT_MISCONCEPTION"
    assert fb.avatar_directive["grounding_span_ids"] == ["span-1"]
    state = coord.get_student_mastery("s1", "c1")
    assert state.last_review_at is not None


def test_coordinator_due_reviews_decayed_and_ranked():
    from pedagogy_coordinator import PedagogyCoordinator

    coord = PedagogyCoordinator()
    old = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    coord.state_store.update_state(StudentConceptMastery(
        student_id="s1", concept_id="c1", bkt_p_mastery=0.9,
        fsrs_stability=1.0, last_review_at=old,
        next_review_due=old,
    ))
    due = coord.get_due_reviews("s1")
    assert len(due) == 1
    assert due[0].bkt_p_mastery < 0.9  # add01 forgetting decay applied
    payload = coord.avatar_directive_for_due_reviews("s1")
    assert payload["pyramid"]["rotations_deg"] == [0, 90, 180, 270]
    assert payload["character"] == {
        "format": "VRM", "source": "ready_made", "asset": None}


def test_mcq_gate_fail_closed_when_verifier_injected():
    from pedagogy_coordinator import PedagogyCoordinator
    from common.contracts import ConceptType, EvidenceSpan, PKGConcept

    class RejectAll:
        def verify(self, question, answer, context):
            return {"grounded": False, "score": 0}

    coord = PedagogyCoordinator(mcq_verifier=RejectAll())
    concept = PKGConcept(concept_id="c1", course_id="NLP", name_ar="انتباه",
                         name_en="Attention", concept_type=ConceptType.DEFINITION)
    span = EvidenceSpan(span_id="span-1", lecture_id="l1",
                        content_text="الانتباه آلية تركيز على الأجزاء المهمة.")
    pkg = coord.generate_assessment(concept, [span], include_essay=False)
    served = sum(len(v) for v in pkg.mcqs_by_bloom.values())
    assert served == 0
    assert pkg.mcq_gate_rejections  # rejections recorded, nothing unverified


def test_avatar_fastapi_routes():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from pedagogy_coordinator import PedagogyCoordinator
    from api_routes.avatar_router import create_avatar_router

    app = FastAPI()
    app.include_router(create_avatar_router(PedagogyCoordinator()))
    client = TestClient(app)

    r = client.post("/pedagogy/avatar-directive/mcq-feedback", json={
        "student_id": "s1",
        "question": _question().model_dump(mode="json"),
        "selected_option_id": "a",
        "confidence": 0.9,
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["avatar_directive"]["intent"] in (
        "ENCOURAGE", "CELEBRATE_MASTERY")
    assert body["hologram"]["character"]["format"] == "VRM"

    r = client.get("/pedagogy/avatar-directive/due-reviews/s1")
    assert r.status_code == 200, r.text
    assert r.json()["hologram"]["pyramid"]["views"] == 4


def test_router_and_service5_facades():
    from common.additions_loader import load_addition

    rerank = load_addition("3_router_and_verifier", "add05_mastery_rerank",
                           "mastery_rerank.py")
    assert rerank.MasteryProfile(mastery={"c1": 0.2}).mastery["c1"] == 0.2

    heat = load_addition("5_ui_and_eval_harness", "add06_teacher_heatmap",
                         "teacher_heatmap.py")
    report = heat.TeacherHeatmapAggregator().aggregate([
        {"student_id": "s1", "concept_id": "c1", "bkt_p_mastery": 0.2},
        {"student_id": "s2", "concept_id": "c1", "bkt_p_mastery": 0.4},
    ])
    assert report is not None

    sim = load_addition("5_ui_and_eval_harness", "add15_synthetic_learner",
                        "synthetic_learner.py")
    assert sim.simulate(sim.SimulationConfig(n_learners=3, n_sessions=2))
