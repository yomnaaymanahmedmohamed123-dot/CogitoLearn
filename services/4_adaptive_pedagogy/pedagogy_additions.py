"""Wiring facade: pedagogy additions inside Service 4 (Ammar — pedagogy).

The coordinator calls this facade in its real paths:
add01 forgetting decay (due reviews / next-session mastery),
add02 MCQ quality gate (when a Service-3 verifier is injected),
add04 confidence calibration (MCQ responses with a confidence report),
add09 due-review planning. The remaining additions are exposed as
coordinator methods through here: add07 misconception clustering,
add10 prerequisite path, add11 item analysis, add12 CAT selection,
add14 session report, and pedagogy_features.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable, List, Optional, Sequence

from common.additions_loader import load_addition

_SVC = "4_adaptive_pedagogy"


def _mod(addition: str, file: str):
    return load_addition(_SVC, addition, file)


class PedagogyAdditions:
    """Lazy facade — each addition module loads on first use."""

    # add01 — forgetting-aware BKT
    def effective_mastery(self, state: Any, now: Optional[datetime] = None) -> float:
        m = _mod("add01_forgetting_bkt", "forgetting_bkt.py")
        days = m.days_between(getattr(state, "last_review_at", None), now)
        return m.effective_mastery(state, days)

    def decayed_state(self, state: Any, now: Optional[datetime] = None):
        """Read-only decayed copy (never persisted; see add01 double-decay guard)."""
        m = _mod("add01_forgetting_bkt", "forgetting_bkt.py")
        days = m.days_between(getattr(state, "last_review_at", None), now)
        decayed, _audit = m.decay_state(state, days)
        # decay_state may return its own MasteryState type; normalise back
        # to the contract type the coordinator stores.
        if hasattr(state, "model_copy"):
            return state.model_copy(
                update={"bkt_p_mastery": float(decayed.bkt_p_mastery)}
            )
        return decayed

    # add02 — grounded MCQ quality gate (fail-closed)
    def gate_mcqs(self, questions: Sequence[Any], evidence_spans: Sequence[Any],
                  verifier: Any) -> tuple[list, list[dict]]:
        """Return (accepted, rejection_records). Rejected items are dropped."""
        m = _mod("add02_mcq_gate", "mcq_gate.py")
        gate = m.MCQQualityGate(verifier)
        accepted, rejections = [], []
        for q in questions:
            verdict = gate.check(q, evidence_spans)
            if verdict.accepted:
                accepted.append(q)
            else:
                rejections.append({
                    "item_id": getattr(q, "item_id", None),
                    "reasons": [r.to_dict() for r in verdict.reasons],
                })
        return accepted, rejections

    # add04 — confidence calibration
    def calibration_report(self, records: Iterable[Any]):
        return _mod("add04_confidence_calibration",
                    "confidence_calibration.py").calibration_report(list(records))

    def personalize_slip_guess(self, records: Iterable[Any], **kwargs):
        return _mod("add04_confidence_calibration",
                    "confidence_calibration.py").personalize_slip_guess(
                        list(records), **kwargs)

    # add07 — misconception clustering
    def cluster_wrong_answers(self, answers: Sequence[Any], **kwargs):
        return _mod("add07_misconception_clustering",
                    "misconception_clustering.py").cluster_wrong_answers(
                        list(answers), **kwargs)

    # add09 — due review planner
    def plan_due_reviews(self, states: Sequence[Any], **kwargs):
        return _mod("add09_due_review_planner",
                    "due_review_planner.py").plan_session(list(states), **kwargs)

    def ranked_due_reviews(self, states: Sequence[Any], **kwargs):
        return _mod("add09_due_review_planner",
                    "due_review_planner.py").get_due_reviews(list(states), **kwargs)

    # add10 — prerequisite path
    def prerequisite_graph(self, concepts: Iterable[Any], edges: Iterable[Any]):
        m = _mod("add10_prereq_path", "prereq_path.py")
        return m.PrerequisiteGraph.from_pkg(list(concepts), list(edges))

    # add11 — item analysis
    def analyze_items(self, scores: Sequence[Sequence[float]], **kwargs):
        return _mod("add11_item_analysis", "item_analysis.py").analyze_responses(
            scores, **kwargs)

    # add12 — IRT CAT selector (legacy AdaptiveItemSelector stays as fallback)
    def cat_selector(self, **kwargs):
        return _mod("add12_irt_cat_selector", "irt_cat_selector.py").CATSelector(**kwargs)

    def cat_should_stop(self, *args, **kwargs):
        return _mod("add12_irt_cat_selector", "irt_cat_selector.py").should_stop(
            *args, **kwargs)

    # add14 — session report
    def session_report(self, *args, **kwargs):
        m = _mod("add14_session_report", "session_report.py")
        return m.SessionReportBuilder().build(*args, **kwargs)

    # pedagogy_features (adaptive planner / misconception detector / review builder)
    def pedagogy_feature(self, name: str):
        files = {
            "adaptive_question_planner": "adaptive_question_planner.py",
            "misconception_detector": "text_misconception_detector.py",
            "review_session_builder": "review_session_builder.py",
        }
        return _mod("pedagogy_features", files[name])
