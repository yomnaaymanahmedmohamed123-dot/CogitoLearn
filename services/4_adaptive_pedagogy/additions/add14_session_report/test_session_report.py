"""pytest suite for add14 Session Report Builder. Stdlib-only inputs."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from session_report import (
    EssayResult,
    MasterySnapshot,
    McqResult,
    ReportWeights,
    SessionReportBuilder,
    classify_mastery,
    grade_band,
)


def full_session(builder=None):
    return (builder or SessionReportBuilder()).build(
        student_id="s1",
        session_id="sess-1",
        generated_at="2026-12-11T18:00:00+00:00",
        concept_names_ar={"c1": "الحلقات", "c2": "الاستدعاء الذاتي"},
        mcq_results=[
            McqResult("q1", "c1", True, bloom_level="APPLY"),
            McqResult("q2", "c1", True, bloom_level="APPLY"),
            McqResult(
                "q3",
                "c2",
                False,
                bloom_level="ANALYZE",
                misconception_id="MISC_BASE",
                misconception_explanation="لا حالة توقف",
            ),
            McqResult(
                "q4",
                "c2",
                False,
                bloom_level="ANALYZE",
                misconception_id="MISC_BASE",
                misconception_explanation="لا حالة توقف",
            ),
        ],
        essay_results=[
            EssayResult(
                "e1",
                "c1",
                90.0,
                criterion_scores={"content": 36, "structure": 18},
                criterion_max={"content": 40, "structure": 20},
            ),
            EssayResult(
                "e2",
                "c2",
                50.0,
                criterion_scores={"content": 20, "structure": 8},
                criterion_max={"content": 40, "structure": 20},
            ),
        ],
        mastery=[
            MasterySnapshot("c1", p_mastery_after=0.97, p_mastery_before=0.80),
            MasterySnapshot("c2", p_mastery_after=0.42, p_mastery_before=0.55),
        ],
    )


def test_full_session_aggregates():
    r = full_session()
    assert (r.mcq_total, r.mcq_correct, r.mcq_accuracy) == (4, 2, 0.5)
    assert r.mcq_by_bloom["APPLY"]["accuracy"] == 1.0
    assert r.mcq_by_bloom["ANALYZE"]["accuracy"] == 0.0
    assert r.essay_count == 2 and r.essay_mean_percent == 70.0
    assert r.essay_pass_count == 1  # >= 70 cut, same as coordinator
    # content: (90+50)/2=70 ; structure: (90+40)/2=65 -> weakest structure
    assert r.criterion_means_percent == {"content": 70.0, "structure": 65.0}
    assert r.weakest_criterion == "structure"
    assert (r.mastered_count, r.learning_count, r.unlearned_count) == (1, 0, 1)
    assert r.mean_mastery_after == pytest.approx(0.695)
    assert r.mean_mastery_delta == pytest.approx(0.02)
    assert r.newly_mastered == ["c1"]
    assert r.regressed == ["c2"]  # -0.13 <= -0.10
    assert r.top_misconceptions[0]["misconception_id"] == "MISC_BASE"
    assert r.top_misconceptions[0]["count"] == 2
    # overall = .45*50 + .35*70 + .20*69.5 = 22.5+24.5+13.9
    assert r.overall_percent == pytest.approx(60.9)
    assert r.grade_band_ar == "جيد"
    assert r.weights_used == {"mcq": 0.45, "essay": 0.35, "mastery": 0.2}


def test_per_concept_fusion():
    r = full_session()
    by_id = {c.concept_id: c for c in r.per_concept}
    assert by_id["c1"].concept_name_ar == "الحلقات"
    assert by_id["c1"].mcq_accuracy == 1.0
    assert by_id["c1"].essay_mean_percent == 90.0
    assert by_id["c1"].mastery_level == "MASTERED"
    assert by_id["c2"].misconceptions == ["MISC_BASE"]
    assert by_id["c2"].mastery_delta == pytest.approx(-0.13)
    # Arabic narrative names the newly mastered concept and the repeat error
    assert any("الحلقات" in s for s in r.strengths_ar)
    assert any("MISC_BASE" in w for w in r.weaknesses_ar)
    assert r.recommendations_ar  # never empty


def test_markdown_and_json_are_student_ready():
    r = full_session()
    md = r.to_markdown()
    assert "# تقرير الجلسة — sess-1" in md
    assert "60.9%" in md and "MISC_BASE (×2)" in md
    data = json.loads(r.to_json())
    assert data["overall_percent"] == pytest.approx(60.9)
    assert data["per_concept"][0]["mcq_accuracy"] == 1.0
    assert data["generated_at"] == "2026-12-11T18:00:00+00:00"


def test_single_family_renormalises_weights():
    r = SessionReportBuilder().build(
        student_id="s1",
        session_id="x",
        mcq_results=[McqResult("q1", "c1", True), McqResult("q2", "c1", False)],
    )
    assert r.overall_percent == 50.0
    assert r.weights_used == {"mcq": 1.0}
    assert r.essay_mean_percent is None and r.mean_mastery_after is None


def test_custom_weights():
    builder = SessionReportBuilder(ReportWeights(mcq=1, essay=1, mastery=0))
    r = full_session(builder)
    assert r.overall_percent == pytest.approx(60.0)  # (50+70)/2
    with pytest.raises(ValueError):
        ReportWeights(mcq=0, essay=0, mastery=0)
    with pytest.raises(ValueError):
        ReportWeights(mcq=-1)


def test_empty_session_rejected():
    with pytest.raises(ValueError, match="empty session"):
        SessionReportBuilder().build(student_id="s1", session_id="x")


def test_coordinator_shaped_dicts_and_objects():
    """ResponseFeedback / EssayFeedback / StudentConceptMastery shapes."""
    mcq_feedback = {  # ResponseFeedback.model_dump()
        "student_id": "s1",
        "concept_id": "c1",
        "item_id": "q1",
        "is_correct": False,
        "selected_option_id": "opt_b",
        "correct_option_id": "opt_a",
        "misconception_id": "M1",
        "misconception_explanation": "خلط",
        "previous_mastery": 0.4,
        "updated_mastery": 0.35,
        "mastery_level": "UNLEARNED",
    }
    essay_feedback = SimpleNamespace(  # EssayFeedback with .evaluation
        student_id="s1",
        concept_id="c1",
        item_id="e1",
        evaluation=SimpleNamespace(
            total_score=14.0,
            max_score=20.0,
            score_percentage=70.0,
            criterion_scores={"content": 14.0},
            feedback_text="جيد",
            strengths=["وضوح"],
            weaknesses=[],
        ),
        previous_mastery=0.35,
        updated_mastery=0.6,
        mastery_level="LEARNING",
    )
    mastery_row = {  # StudentConceptMastery.model_dump()
        "student_id": "s1",
        "concept_id": "c1",
        "bkt_p_mastery": 0.6,
        "bkt_p_slip": 0.1,
        "bkt_p_guess": 0.2,
        "bkt_p_transit": 0.15,
        "next_review_due": "2026-12-14",
    }
    r = SessionReportBuilder().build(
        student_id="s1",
        session_id="x",
        mcq_results=[mcq_feedback],
        essay_results=[essay_feedback],
        mastery=[mastery_row],
        mastery_before={"c1": 0.4},
    )
    assert r.mcq_accuracy == 0.0
    assert r.essay_mean_percent == 70.0 and r.essay_pass_count == 1
    assert r.mean_mastery_after == 0.6
    assert r.mean_mastery_delta == pytest.approx(0.2)


def test_essay_percent_derived_from_total_over_max():
    r = SessionReportBuilder().build(
        student_id="s1",
        session_id="x",
        essay_results=[
            {
                "item_id": "e1",
                "concept_id": "c1",
                "total_score": 15,
                "max_score": 20,
                "criterion_scores": {},
            }
        ],
    )
    assert r.essay_mean_percent == 75.0


def test_recognition_without_recall_flagged():
    r = SessionReportBuilder().build(
        student_id="s1",
        session_id="x",
        concept_names_ar={"c1": "الكسور"},
        mcq_results=[McqResult(f"q{i}", "c1", True) for i in range(5)],
        essay_results=[EssayResult("e1", "c1", 40.0)],
    )
    assert any("استدعاء ضعيف" in w for w in r.weaknesses_ar)


def test_validation():
    with pytest.raises(ValueError):
        EssayResult("e1", "c1", 101.0)  # percent is 0..100, not 0..1 scaled up
    with pytest.raises(ValueError):
        EssayResult(
            "e1", "c1", 50.0, criterion_scores={"a": 30}, criterion_max={"a": 20}
        )
    with pytest.raises(ValueError):
        MasterySnapshot("c1", p_mastery_after=1.2)
    with pytest.raises(ValueError):
        McqResult("", "c1", True)
    assert classify_mastery(0.95) == "MASTERED"
    assert classify_mastery(0.50) == "LEARNING"
    assert classify_mastery(0.49) == "UNLEARNED"
    assert grade_band(90) == "ممتاز" and grade_band(10) == "يحتاج إعادة تأسيس"


def test_deterministic():
    assert full_session().to_json() == full_session().to_json()
