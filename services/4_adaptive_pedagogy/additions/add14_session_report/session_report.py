"""Session Report Builder for CogitoLearn (addition add14).

Fuses the three result families a study session produces into ONE report:

1. MCQ results        -- correctness, Bloom level, misconception tags
                         (shape of ``PedagogyCoordinator.process_mcq_response``
                         -> ``ResponseFeedback`` in Service 4).
2. Essay results      -- 0..100 percentage + per-criterion rubric scores
                         (shape of ``EssayEvaluationResult`` /
                         ``EssayFeedback.evaluation``; note the original
                         ``score_percentage`` is 0..100, not 0..1).
3. Mastery snapshots  -- BKT ``bkt_p_mastery`` before/after the session
                         (shape of ``StudentConceptMastery``; thresholds
                         MASTERED >= 0.95, LEARNING >= 0.50, else UNLEARNED,
                         mirroring ``BKTUpdater.classify_mastery``).

Design rules
------------
* Standard library only (dataclasses). No pydantic / FastAPI import, so the
  module drops into Service 4 or Service 5 without new dependencies and the
  tests run anywhere.
* Inputs may be the module's own dataclasses, plain ``dict``\\ s (e.g.
  ``feedback.model_dump()``), or any object with matching attributes
  (the coordinator's pydantic models). Adapters normalise all three.
* Deterministic: same inputs -> same report, same Arabic recommendations.
  No LLM call, no clock dependence except the caller-supplied timestamp.
* Missing families degrade gracefully: a session with only MCQs still gets
  a report; the overall score renormalises over the families present.
  A completely empty session is rejected -- a report about nothing would
  silently look like a real (zero) result.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

__all__ = [
    "ConceptSummary",
    "EssayResult",
    "MasterySnapshot",
    "McqResult",
    "ReportWeights",
    "SessionReport",
    "SessionReportBuilder",
    "classify_mastery",
    "grade_band",
]

# BKT thresholds, kept identical to bkt_engine.BKTUpdater defaults.
MASTERED_THRESHOLD = 0.95
LEARNING_THRESHOLD = 0.50
# Essay "success" cut used by the coordinator (process_essay_response).
ESSAY_PASS_PERCENT = 70.0


def classify_mastery(p_mastery: float) -> str:
    """MASTERED / LEARNING / UNLEARNED, same cuts as BKTUpdater."""
    if not 0.0 <= p_mastery <= 1.0:
        raise ValueError(f"p_mastery must be in [0, 1], got {p_mastery}")
    if p_mastery >= MASTERED_THRESHOLD:
        return "MASTERED"
    if p_mastery >= LEARNING_THRESHOLD:
        return "LEARNING"
    return "UNLEARNED"


def grade_band(overall_percent: float) -> str:
    """Arabic band label for a 0..100 overall score."""
    if overall_percent >= 85:
        return "ممتاز"
    if overall_percent >= 70:
        return "جيد جدًا"
    if overall_percent >= 55:
        return "جيد"
    if overall_percent >= 40:
        return "يحتاج دعمًا"
    return "يحتاج إعادة تأسيس"


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class McqResult:
    """One answered MCQ item in the session."""

    item_id: str
    concept_id: str
    is_correct: bool
    bloom_level: str | None = None
    misconception_id: str | None = None
    misconception_explanation: str | None = None
    response_time_sec: float | None = None

    def __post_init__(self) -> None:
        if not self.item_id or not self.concept_id:
            raise ValueError("McqResult requires item_id and concept_id")
        if self.response_time_sec is not None and self.response_time_sec < 0:
            raise ValueError("response_time_sec must be >= 0")


@dataclass(frozen=True)
class EssayResult:
    """One graded essay answer, score as percent (0..100)."""

    item_id: str
    concept_id: str
    score_percent: float  # 0..100, like EssayEvaluationResult.score_percentage
    criterion_scores: Mapping[str, float] = field(default_factory=dict)
    criterion_max: Mapping[str, float] = field(default_factory=dict)
    bloom_level: str | None = None
    strengths: Sequence[str] = ()
    weaknesses: Sequence[str] = ()

    def __post_init__(self) -> None:
        if not self.item_id or not self.concept_id:
            raise ValueError("EssayResult requires item_id and concept_id")
        if not 0.0 <= self.score_percent <= 100.0:
            raise ValueError(
                f"score_percent must be in [0, 100], got {self.score_percent}"
            )
        for name, score in self.criterion_scores.items():
            if score < 0:
                raise ValueError(f"criterion {name!r} score must be >= 0")
            cap = self.criterion_max.get(name)
            if cap is not None and score > cap:
                raise ValueError(f"criterion {name!r} score {score} exceeds max {cap}")


@dataclass(frozen=True)
class MasterySnapshot:
    """Mastery of one concept before/after the session."""

    concept_id: str
    p_mastery_after: float
    p_mastery_before: float | None = None
    concept_name_ar: str | None = None
    next_review_due: str | None = None

    def __post_init__(self) -> None:
        if not self.concept_id:
            raise ValueError("MasterySnapshot requires concept_id")
        classify_mastery(self.p_mastery_after)  # range check
        if self.p_mastery_before is not None:
            classify_mastery(self.p_mastery_before)

    @property
    def delta(self) -> float | None:
        """Mastery change (after - before), or None when before is unknown."""
        if self.p_mastery_before is None:
            return None
        return round(self.p_mastery_after - self.p_mastery_before, 4)

    @property
    def level_after(self) -> str:
        """Mastery band after the session (see classify_mastery)."""
        return classify_mastery(self.p_mastery_after)


@dataclass(frozen=True)
class ReportWeights:
    """Relative weight of each family in the overall score.

    Weights need not sum to 1; absent families are dropped and the rest
    renormalised. Mastery uses the mean *after* mastery (state), not the
    delta -- a student who entered already-mastered should not be punished
    for having little room to gain; the delta is reported separately.
    """

    mcq: float = 0.45
    essay: float = 0.35
    mastery: float = 0.20

    def __post_init__(self) -> None:
        if min(self.mcq, self.essay, self.mastery) < 0:
            raise ValueError("weights must be >= 0")
        if self.mcq + self.essay + self.mastery <= 0:
            raise ValueError("at least one weight must be > 0")


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------


@dataclass
class ConceptSummary:
    """Per-concept roll-up shown in the report."""

    concept_id: str
    concept_name_ar: str | None = None
    mcq_total: int = 0
    mcq_correct: int = 0
    essay_count: int = 0
    essay_mean_percent: float | None = None
    mastery_before: float | None = None
    mastery_after: float | None = None
    mastery_delta: float | None = None
    mastery_level: str | None = None
    misconceptions: list[str] = field(default_factory=list)

    @property
    def mcq_accuracy(self) -> float | None:
        """Fraction of MCQs answered correctly, or None when none attempted."""
        if self.mcq_total == 0:
            return None
        return round(self.mcq_correct / self.mcq_total, 4)


@dataclass
class SessionReport:
    """Complete session report: scores, per-concept detail, narrative."""

    student_id: str
    session_id: str
    generated_at: str
    overall_percent: float
    grade_band_ar: str
    # MCQ family
    mcq_total: int
    mcq_correct: int
    mcq_accuracy: float | None
    mcq_by_bloom: dict[str, dict[str, Any]]
    # Essay family
    essay_count: int
    essay_mean_percent: float | None
    essay_pass_count: int
    weakest_criterion: str | None
    criterion_means_percent: dict[str, float]
    # Mastery family
    concepts_tracked: int
    mastered_count: int
    learning_count: int
    unlearned_count: int
    mean_mastery_before: float | None
    mean_mastery_after: float | None
    mean_mastery_delta: float | None
    newly_mastered: list[str]
    regressed: list[str]
    # Cross-family
    per_concept: list[ConceptSummary]
    top_misconceptions: list[dict[str, Any]]
    strengths_ar: list[str]
    weaknesses_ar: list[str]
    recommendations_ar: list[str]
    weights_used: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable dict form, mcq_accuracy filled per concept."""
        data = asdict(self)
        for concept in data["per_concept"]:
            total = concept["mcq_total"]
            concept["mcq_accuracy"] = (
                round(concept["mcq_correct"] / total, 4) if total else None
            )
        return data

    def to_json(self, *, indent: int = 2) -> str:
        """The report as a JSON string (Arabic kept readable)."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def to_markdown(self) -> str:
        """Student-facing Arabic summary (RTL-friendly plain Markdown)."""
        lines = [
            f"# تقرير الجلسة — {self.session_id}",
            "",
            f"- الطالب: {self.student_id}",
            f"- النتيجة العامة: {self.overall_percent:.1f}% ({self.grade_band_ar})",
        ]
        if self.mcq_total:
            lines.append(
                f"- اختيار من متعدد: {self.mcq_correct}/{self.mcq_total} "
                f"({(self.mcq_accuracy or 0) * 100:.0f}%)"
            )
        if self.essay_count:
            lines.append(
                f"- أسئلة مقالية: {self.essay_count} سؤال، "
                f"المتوسط {self.essay_mean_percent:.1f}%، "
                f"ناجح {self.essay_pass_count}/{self.essay_count}"
            )
        if self.concepts_tracked:
            delta = (
                f"، التغيّر {self.mean_mastery_delta:+.2f}"
                if self.mean_mastery_delta is not None
                else ""
            )
            lines.append(
                f"- الإتقان (BKT): متوسط {self.mean_mastery_after:.2f}{delta} — "
                f"متقَن {self.mastered_count}، قيد التعلم {self.learning_count}، "
                f"غير متقَن {self.unlearned_count}"
            )
        if self.newly_mastered:
            lines.append(
                f"- مفاهيم أُتقنت في هذه الجلسة: {', '.join(self.newly_mastered)}"
            )
        if self.top_misconceptions:
            tags = ", ".join(
                f"{m['misconception_id']} (×{m['count']})"
                for m in self.top_misconceptions
            )
            lines.append(f"- أكثر المفاهيم الخاطئة تكرارًا: {tags}")
        if self.strengths_ar:
            lines += ["", "## نقاط القوة"] + [f"- {s}" for s in self.strengths_ar]
        if self.weaknesses_ar:
            lines += ["", "## نقاط تحتاج عملًا"] + [f"- {s}" for s in self.weaknesses_ar]
        if self.recommendations_ar:
            lines += ["", "## الخطوة التالية"] + [
                f"{i}. {r}" for i, r in enumerate(self.recommendations_ar, 1)
            ]
        return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Adapters: dict / pydantic object / dataclass  ->  module inputs
# --------------------------------------------------------------------------


def _get(obj: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(obj, Mapping) and obj.get(name) is not None:
            return obj[name]
        if not isinstance(obj, Mapping) and getattr(obj, name, None) is not None:
            return getattr(obj, name)
    return default


def _as_mcq(obj: Any) -> McqResult:
    if isinstance(obj, McqResult):
        return obj
    bloom = _get(obj, "bloom_level")
    return McqResult(
        item_id=str(_get(obj, "item_id")),
        concept_id=str(_get(obj, "concept_id")),
        is_correct=bool(_get(obj, "is_correct")),
        bloom_level=getattr(bloom, "value", bloom),
        misconception_id=_get(obj, "misconception_id"),
        misconception_explanation=_get(obj, "misconception_explanation"),
        response_time_sec=_get(obj, "response_time_sec"),
    )


def _as_essay(obj: Any) -> EssayResult:
    if isinstance(obj, EssayResult):
        return obj
    # EssayFeedback wraps the scores in .evaluation; a bare
    # EssayEvaluationResult carries them directly but has no ids.
    evaluation = _get(obj, "evaluation", default=obj)
    percent = _get(evaluation, "score_percentage", "score_percent")
    if percent is None:
        total, cap = _get(evaluation, "total_score"), _get(evaluation, "max_score")
        if total is None or not cap:
            raise ValueError("essay input needs score_percentage or total/max score")
        percent = 100.0 * float(total) / float(cap)
    bloom = _get(obj, "bloom_level")
    return EssayResult(
        item_id=str(_get(obj, "item_id")),
        concept_id=str(_get(obj, "concept_id")),
        score_percent=float(percent),
        criterion_scores=dict(_get(evaluation, "criterion_scores", default={}) or {}),
        bloom_level=getattr(bloom, "value", bloom),
        strengths=tuple(_get(evaluation, "strengths", default=()) or ()),
        weaknesses=tuple(_get(evaluation, "weaknesses", default=()) or ()),
    )


def _as_mastery(obj: Any, before: Mapping[str, float] | None = None) -> MasterySnapshot:
    if isinstance(obj, MasterySnapshot):
        return obj
    concept_id = str(_get(obj, "concept_id"))
    after = _get(obj, "p_mastery_after", "bkt_p_mastery", "updated_mastery")
    if after is None:
        raise ValueError(f"mastery input for {concept_id!r} has no p_mastery value")
    before_value = _get(obj, "p_mastery_before", "previous_mastery")
    if before_value is None and before is not None:
        before_value = before.get(concept_id)
    return MasterySnapshot(
        concept_id=concept_id,
        p_mastery_after=float(after),
        p_mastery_before=None if before_value is None else float(before_value),
        concept_name_ar=_get(obj, "concept_name_ar"),
        next_review_due=_get(obj, "next_review_due"),
    )


# --------------------------------------------------------------------------
# Builder
# --------------------------------------------------------------------------


class SessionReportBuilder:
    """Builds a SessionReport from MCQ, essay and mastery inputs."""

    def __init__(self, weights: ReportWeights | None = None) -> None:
        self.weights = weights or ReportWeights()

    def build(
        self,
        *,
        student_id: str,
        session_id: str,
        mcq_results: Iterable[Any] = (),
        essay_results: Iterable[Any] = (),
        mastery: Iterable[Any] = (),
        mastery_before: Mapping[str, float] | None = None,
        concept_names_ar: Mapping[str, str] | None = None,
        generated_at: str | None = None,
    ) -> SessionReport:
        """Build one report. ``mastery_before`` maps concept_id -> p_mastery
        at session start, for snapshots that only carry the after value
        (e.g. ``StudentConceptMastery`` rows read at session end)."""
        mcqs = [_as_mcq(m) for m in mcq_results]
        essays = [_as_essay(e) for e in essay_results]
        snapshots = [_as_mastery(s, mastery_before) for s in mastery]
        if not mcqs and not essays and not snapshots:
            raise ValueError(
                "empty session: pass at least one MCQ, essay, or mastery result"
            )
        names = dict(concept_names_ar or {})

        # ---- MCQ family -------------------------------------------------
        mcq_correct = sum(1 for m in mcqs if m.is_correct)
        mcq_accuracy = round(mcq_correct / len(mcqs), 4) if mcqs else None
        by_bloom: dict[str, dict[str, Any]] = {}
        bloom_groups: dict[str, list[McqResult]] = defaultdict(list)
        for m in mcqs:
            bloom_groups[m.bloom_level or "UNSPECIFIED"].append(m)
        for level, group in sorted(bloom_groups.items()):
            correct = sum(1 for m in group if m.is_correct)
            by_bloom[level] = {
                "total": len(group),
                "correct": correct,
                "accuracy": round(correct / len(group), 4),
            }
        misconception_counter = Counter(
            m.misconception_id for m in mcqs if not m.is_correct and m.misconception_id
        )
        explanations = {
            m.misconception_id: m.misconception_explanation
            for m in mcqs
            if m.misconception_id and m.misconception_explanation
        }
        top_misconceptions = [
            {
                "misconception_id": mid,
                "count": count,
                "explanation": explanations.get(mid),
            }
            for mid, count in misconception_counter.most_common(5)
        ]

        # ---- Essay family -----------------------------------------------
        essay_mean = (
            round(sum(e.score_percent for e in essays) / len(essays), 2)
            if essays
            else None
        )
        essay_pass = sum(1 for e in essays if e.score_percent >= ESSAY_PASS_PERCENT)
        # Criterion means as % of cap when caps are known, else raw means
        # only rank criteria sharing a scale -- flagged by keeping raw key.
        crit_pct: dict[str, list[float]] = defaultdict(list)
        for e in essays:
            for name, score in e.criterion_scores.items():
                cap = e.criterion_max.get(name)
                crit_pct[name].append(100.0 * score / cap if cap else float(score))
        criterion_means = {
            name: round(sum(v) / len(v), 2) for name, v in sorted(crit_pct.items())
        }
        weakest_criterion = (
            min(criterion_means, key=criterion_means.get) if criterion_means else None
        )

        # ---- Mastery family ---------------------------------------------
        levels = Counter(s.level_after for s in snapshots)
        mean_after = (
            round(sum(s.p_mastery_after for s in snapshots) / len(snapshots), 4)
            if snapshots
            else None
        )
        with_before = [s for s in snapshots if s.p_mastery_before is not None]
        mean_before = (
            round(sum(s.p_mastery_before for s in with_before) / len(with_before), 4)
            if with_before
            else None
        )
        mean_delta = (
            round(sum(s.delta for s in with_before) / len(with_before), 4)
            if with_before
            else None
        )
        newly_mastered = [
            s.concept_id
            for s in snapshots
            if s.level_after == "MASTERED"
            and s.p_mastery_before is not None
            and classify_mastery(s.p_mastery_before) != "MASTERED"
        ]
        regressed = [
            s.concept_id
            for s in with_before
            if s.delta is not None and s.delta <= -0.10
        ]

        # ---- Per-concept fusion -----------------------------------------
        concepts: dict[str, ConceptSummary] = {}

        def get_or_create_concept(cid: str) -> ConceptSummary:
            """Fetch the ConceptSummary for cid, creating it on first use."""
            if cid not in concepts:
                concepts[cid] = ConceptSummary(
                    concept_id=cid, concept_name_ar=names.get(cid)
                )
            return concepts[cid]

        for m in mcqs:
            c = get_or_create_concept(m.concept_id)
            c.mcq_total += 1
            c.mcq_correct += int(m.is_correct)
            if (
                not m.is_correct
                and m.misconception_id
                and m.misconception_id not in c.misconceptions
            ):
                c.misconceptions.append(m.misconception_id)
        essay_by_concept: dict[str, list[float]] = defaultdict(list)
        for e in essays:
            essay_by_concept[e.concept_id].append(e.score_percent)
        for cid, scores in essay_by_concept.items():
            c = get_or_create_concept(cid)
            c.essay_count = len(scores)
            c.essay_mean_percent = round(sum(scores) / len(scores), 2)
        for s in snapshots:
            c = get_or_create_concept(s.concept_id)
            c.concept_name_ar = c.concept_name_ar or s.concept_name_ar
            c.mastery_before = s.p_mastery_before
            c.mastery_after = s.p_mastery_after
            c.mastery_delta = s.delta
            c.mastery_level = s.level_after
        per_concept = [concepts[cid] for cid in sorted(concepts)]

        # ---- Overall score (renormalise over present families) ----------
        components: dict[str, float] = {}
        if mcqs:
            components["mcq"] = (mcq_accuracy or 0.0) * 100.0
        if essays:
            components["essay"] = essay_mean or 0.0
        if snapshots:
            components["mastery"] = (mean_after or 0.0) * 100.0
        raw_weights = {
            "mcq": self.weights.mcq,
            "essay": self.weights.essay,
            "mastery": self.weights.mastery,
        }
        weight_sum = sum(raw_weights[k] for k in components)
        if weight_sum <= 0:
            raise ValueError("present families all have zero weight")
        weights_used = {k: round(raw_weights[k] / weight_sum, 4) for k in components}
        overall = round(
            sum(components[k] * raw_weights[k] for k in components) / weight_sum, 2
        )

        strengths, weaknesses, recommendations = self._narrative(
            mcq_accuracy=mcq_accuracy,
            by_bloom=by_bloom,
            essay_mean=essay_mean,
            weakest_criterion=weakest_criterion,
            criterion_means=criterion_means,
            newly_mastered=newly_mastered,
            regressed=regressed,
            unlearned=[s.concept_id for s in snapshots if s.level_after == "UNLEARNED"],
            top_misconceptions=top_misconceptions,
            per_concept=per_concept,
            names=names,
        )

        return SessionReport(
            student_id=student_id,
            session_id=session_id,
            generated_at=generated_at or datetime.now(UTC).isoformat(),
            overall_percent=overall,
            grade_band_ar=grade_band(overall),
            mcq_total=len(mcqs),
            mcq_correct=mcq_correct,
            mcq_accuracy=mcq_accuracy,
            mcq_by_bloom=by_bloom,
            essay_count=len(essays),
            essay_mean_percent=essay_mean,
            essay_pass_count=essay_pass,
            weakest_criterion=weakest_criterion,
            criterion_means_percent=criterion_means,
            concepts_tracked=len(snapshots),
            mastered_count=levels.get("MASTERED", 0),
            learning_count=levels.get("LEARNING", 0),
            unlearned_count=levels.get("UNLEARNED", 0),
            mean_mastery_before=mean_before,
            mean_mastery_after=mean_after,
            mean_mastery_delta=mean_delta,
            newly_mastered=newly_mastered,
            regressed=regressed,
            per_concept=per_concept,
            top_misconceptions=top_misconceptions,
            strengths_ar=strengths,
            weaknesses_ar=weaknesses,
            recommendations_ar=recommendations,
            weights_used=weights_used,
        )

    # -- deterministic Arabic narrative -----------------------------------
    @staticmethod
    def _narrative(**kw: Any) -> tuple[list[str], list[str], list[str]]:
        strengths: list[str] = []
        weaknesses: list[str] = []
        recommendations: list[str] = []
        names: Mapping[str, str] = kw["names"]

        def concept_label(cid: str) -> str:
            """Arabic concept name when known, else the concept id."""
            return names.get(cid, cid)

        acc = kw["mcq_accuracy"]
        if acc is not None and acc >= 0.85:
            strengths.append(f"دقة عالية في الاختيار من متعدد ({acc * 100:.0f}%).")
        elif acc is not None and acc < 0.55:
            weaknesses.append(f"دقة الاختيار من متعدد منخفضة ({acc * 100:.0f}%).")
            recommendations.append(
                "راجع المفاهيم الأساسية ثم أعد مجموعة اختيار من متعدد قصيرة قبل التقدم."
            )
        for level, stats in kw["by_bloom"].items():
            if (
                stats["total"] >= 2
                and stats["accuracy"] < 0.5
                and level != "UNSPECIFIED"
            ):
                weaknesses.append(
                    f"ضعف في مستوى بلوم {level} ({stats['correct']}/{stats['total']})."
                )
                recommendations.append(
                    f"درّب أسئلة بمستوى {level} تحديدًا في الجلسة القادمة."
                )

        if kw["essay_mean"] is not None and kw["essay_mean"] >= 85:
            strengths.append(f"أداء مقالي قوي (متوسط {kw['essay_mean']:.0f}%).")
        elif kw["essay_mean"] is not None and kw["essay_mean"] < ESSAY_PASS_PERCENT:
            weaknesses.append(
                f"الأداء المقالي دون حد النجاح (متوسط {kw['essay_mean']:.0f}%)."
            )
        if kw["weakest_criterion"]:
            worst = kw["criterion_means"][kw["weakest_criterion"]]
            if worst < 60:
                weaknesses.append(
                    f"أضعف معيار في التقييم المقالي: {kw['weakest_criterion']} ({worst:.0f})."
                )
                recommendations.append(
                    f"ركّز في الإجابة المقالية القادمة على معيار «{kw['weakest_criterion']}»."
                )

        if kw["newly_mastered"]:
            strengths.append(
                "أتقن مفاهيم جديدة: "
                + "، ".join(concept_label(c) for c in kw["newly_mastered"])
                + "."
            )
        if kw["regressed"]:
            weaknesses.append(
                "تراجع إتقان: "
                + "، ".join(concept_label(c) for c in kw["regressed"])
                + "."
            )
            recommendations.append(
                "جدوِل مراجعة قريبة (FSRS) للمفاهيم المتراجعة قبل إضافة مفاهيم جديدة."
            )
        if kw["unlearned"]:
            recommendations.append(
                "ابدأ الجلسة القادمة بالمفاهيم غير المتقنة: "
                + "، ".join(concept_label(c) for c in kw["unlearned"][:3])
                + "."
            )
        for misc in kw["top_misconceptions"][:2]:
            if misc["count"] >= 2:
                weaknesses.append(
                    f"مفهوم خاطئ متكرر {misc['misconception_id']} (×{misc['count']})."
                )
                recommendations.append(
                    f"عالج المفهوم الخاطئ {misc['misconception_id']} بشرح مقابل ومثال مضاد."
                )
        # Concepts where MCQ and essay disagree: recognition without recall.
        for c in kw["per_concept"]:
            if (
                c.mcq_accuracy is not None
                and c.mcq_accuracy >= 0.8
                and c.essay_mean_percent is not None
                and c.essay_mean_percent < ESSAY_PASS_PERCENT
            ):
                weaknesses.append(
                    f"«{concept_label(c.concept_id)}»: تمييز جيد في الاختيار من متعدد "
                    "لكن استدعاء ضعيف في المقالي."
                )
                recommendations.append(
                    f"درّب «{concept_label(c.concept_id)}» بأسئلة مقالية قصيرة من الذاكرة."
                )
        if not recommendations:
            recommendations.append(
                "واصل خطة الجلسات المنتظمة وارفع مستوى بلوم تدريجيًا."
            )
        # De-duplicate, keep order.
        recommendations = list(dict.fromkeys(recommendations))
        return strengths, weaknesses, recommendations
