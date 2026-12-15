"""Runnable demo: python3 example.py  (stdlib only, no coordinator needed)."""

from session_report import EssayResult, MasterySnapshot, McqResult, SessionReportBuilder

report = SessionReportBuilder().build(
    student_id="student-1",
    session_id="session-2026-12-11-01",
    concept_names_ar={"c_loops": "الحلقات", "c_recursion": "الاستدعاء الذاتي"},
    mcq_results=[
        McqResult("q1", "c_loops", True, bloom_level="APPLY"),
        McqResult("q2", "c_loops", True, bloom_level="APPLY"),
        McqResult(
            "q3",
            "c_recursion",
            False,
            bloom_level="ANALYZE",
            misconception_id="MISC_BASE_CASE",
            misconception_explanation="نسيان حالة التوقف",
        ),
        McqResult(
            "q4",
            "c_recursion",
            False,
            bloom_level="ANALYZE",
            misconception_id="MISC_BASE_CASE",
            misconception_explanation="نسيان حالة التوقف",
        ),
    ],
    essay_results=[
        EssayResult(
            "e1",
            "c_loops",
            88.0,
            criterion_scores={"content": 36, "structure": 16},
            criterion_max={"content": 40, "structure": 20},
        ),
        EssayResult(
            "e2",
            "c_recursion",
            52.0,
            criterion_scores={"content": 20, "structure": 10},
            criterion_max={"content": 40, "structure": 20},
        ),
    ],
    mastery=[
        MasterySnapshot("c_loops", p_mastery_after=0.97, p_mastery_before=0.80),
        MasterySnapshot("c_recursion", p_mastery_after=0.42, p_mastery_before=0.55),
    ],
)

if __name__ == "__main__":
    print(report.to_markdown())
    print(report.to_json())
