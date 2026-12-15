"""
Due Review Planner — ترتيب مراجعات FSRS المستحقة بالأولوية
============================================================
إضافة مستقلة (stdlib فقط) فوق مُجدوِل FSRS الحالي في CogitoLearn
(``services/4_adaptive_pedagogy/fsrs_scheduler/memory_optimizer.py``).

المشكلة التي تحلّها:
    ``FSRSScheduler.get_due_concepts`` يُرجع المستحقّ فقط، بلا ترتيب.
    عند تراكم مئات المراجعات يحتاج الطالب/الواجهة إلى: ماذا أراجع أولًا؟
    وكم يكفي اليوم؟ هذا الموديول يجيب دون أن يُغيّر أي حالة FSRS:
    لا يعدّل stability/difficulty ولا يحسب موعدًا تاليًا — ذلك يبقى
    عمل ``schedule_review`` بعد تقييم الطالب فعليًا.

المدخلات (duck-typing، بلا اعتماد على pydantic):
    أي كائن بخصائص أو dict بمفاتيح:
      concept_id (إلزامي), student_id (اختياري),
      fsrs_stability, fsrs_difficulty, next_review_due (ISO str | datetime | None)
    واختياريًا إن توفّرت: bkt_p_mastery, last_review_at / last_reviewed_at.
    هذا يطابق ``StudentConceptMastery`` في ``common/contracts.py`` كما هو.

منهج الأولوية (score من 0 إلى 100، قابل للتفسير بمكوّناته):
    retrievability  R = (1 + elapsed / (9*S))^-1     ← نفس معادلة المُجدوِل الحالي
    elapsed: من last_review_at إن وُجد، وإلا تقديرًا:
             interval عند الاحتفاظ المستهدف + أيام التأخير عن الموعد.
    risk      = clamp((1 - R) / 0.5)          خطر النسيان الفعلي الآن
    overdue   = 1 - exp(-overdue_days / S)    التأخير نسبةً إلى الاستقرار:
                                              يوم تأخير لبطاقة S=1 أخطر منه لـ S=60
    difficulty= (D - 1) / 9
    mastery_gap = 1 - bkt_p_mastery           (0.5 محايدة إن غابت)
    score = 100 * مجموع موزون (الأوزان قابلة للضبط وتُطبَّع تلقائيًا)

    البطاقات الجديدة (next_review_due=None) ليست «منسيّة» بل لم تُدرَس:
    تأخذ درجة ثابتة قابلة للضبط (new_card_score) حتى لا تزاحم المتأخرة
    الخطرة، ويُحدّ عددها في الجلسة بـ max_new.

الاستخدام الأساسي:
    from due_review_planner import get_due_reviews, plan_session
    queue = get_due_reviews(states, limit=30)          # مرتّبة بالأولوية
    plan  = plan_session(states, max_minutes=25)       # جلسة + مؤجَّل + ملخّص
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

__all__ = [
    "DueReviewPlan",
    "PlannedReview",
    "PlannerConfig",
    "get_due_reviews",
    "plan_session",
    "retrievability",
]


# --------------------------------------------------------------------------- #
# الإعدادات
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PlannerConfig:
    """أوزان وحدود الترتيب. كلها قابلة للضبط دون تعديل الكود."""

    desired_retention: float = 0.90  # يطابق FSRSScheduler(desired_retention=0.90)
    weight_risk: float = 0.50  # خطر النسيان (1-R)
    weight_overdue: float = 0.25  # التأخير نسبةً إلى الاستقرار
    weight_difficulty: float = 0.10  # صعوبة FSRS
    weight_mastery_gap: float = 0.15  # فجوة إتقان BKT إن توفّرت
    new_card_score: float = 25.0  # درجة البطاقة الجديدة (0..100)
    minutes_per_review: float = 1.5  # تقدير زمن المراجعة الواحدة
    critical_retrievability: float = 0.70  # R دونها = bucket "critical"

    def __post_init__(self) -> None:
        if not 0.0 < self.desired_retention < 1.0:
            raise ValueError("desired_retention must be in (0, 1)")
        weights = (
            self.weight_risk,
            self.weight_overdue,
            self.weight_difficulty,
            self.weight_mastery_gap,
        )
        if any(w < 0 for w in weights) or sum(weights) <= 0:
            raise ValueError("weights must be >= 0 with a positive sum")
        if not 0.0 <= self.new_card_score <= 100.0:
            raise ValueError("new_card_score must be in [0, 100]")
        if self.minutes_per_review <= 0:
            raise ValueError("minutes_per_review must be > 0")
        if not 0.0 < self.critical_retrievability < 1.0:
            raise ValueError("critical_retrievability must be in (0, 1)")

    @property
    def _weight_sum(self) -> float:
        return (
            self.weight_risk
            + self.weight_overdue
            + self.weight_difficulty
            + self.weight_mastery_gap
        )


# --------------------------------------------------------------------------- #
# النتائج
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PlannedReview:
    """مراجعة واحدة مرتّبة، مع سبب ترتيبها (قابل للعرض على الطالب/المعلّم)."""

    rank: int  # 1-based داخل القائمة المُرجعة
    concept_id: str
    student_id: str | None
    score: float  # 0..100، الأعلى أولًا
    bucket: str  # critical | overdue | due | new | upcoming
    retrievability: float | None  # R الآن (None للجديدة)
    overdue_days: float  # سالبة إن كانت قادمة (upcoming)
    stability: float
    difficulty: float
    next_review_due: str | None  # ISO أو None للجديدة
    is_new: bool
    estimated_minutes: float
    reasons: tuple[str, ...] = ()
    state: Any = field(default=None, repr=False, compare=False)  # الأصل كما مُرّر

    def to_dict(self) -> dict[str, Any]:
        """قاموس JSON-serializable (بلا كائن الحالة الأصلي)."""
        return {
            "rank": self.rank,
            "concept_id": self.concept_id,
            "student_id": self.student_id,
            "score": round(self.score, 2),
            "bucket": self.bucket,
            "retrievability": (
                None if self.retrievability is None else round(self.retrievability, 4)
            ),
            "overdue_days": round(self.overdue_days, 3),
            "stability": self.stability,
            "difficulty": self.difficulty,
            "next_review_due": self.next_review_due,
            "is_new": self.is_new,
            "estimated_minutes": self.estimated_minutes,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class DueReviewPlan:
    """جلسة مراجعة مقترحة + ما تأجّل عنها + ملخّص عددي."""

    items: tuple[PlannedReview, ...]  # ما يُراجَع في هذه الجلسة، مرتّبًا
    deferred: tuple[PlannedReview, ...]  # مستحقّ لكن خارج حدود الجلسة، مرتّبًا
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable dict form: planned items, deferred, summary."""
        return {
            "items": [i.to_dict() for i in self.items],
            "deferred": [i.to_dict() for i in self.deferred],
            "summary": self.summary,
        }


# --------------------------------------------------------------------------- #
# أدوات داخلية
# --------------------------------------------------------------------------- #
def _get(state: Any, name: str, default: Any = None) -> Any:
    if isinstance(state, dict):
        return state.get(name, default)
    return getattr(state, name, default)


def _parse_dt(value: Any) -> datetime | None:
    """ISO str/datetime → datetime واعٍ بالمنطقة. Naive يُفترض UTC.

    يُرجع None إن كان الإدخال None أو غير قابل للتحليل (يُميَّز بينهما
    المُستدعي بفحص القيمة الخام).
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value)  # Python >= 3.11 parses a trailing "Z"
        except ValueError:
            return None
    else:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def retrievability(stability: float, days_elapsed: float) -> float:
    """R(t) = (1 + t/(9S))^-1 — مطابقة لـ FSRSScheduler.calculate_retrievability."""
    if stability <= 0:
        return 0.0
    if days_elapsed <= 0:
        return 1.0
    return max(0.0, min(1.0, (1.0 + days_elapsed / (9.0 * stability)) ** -1.0))


def _score_one(
    state: Any, now: datetime, cfg: PlannerConfig, include_upcoming_days: float
) -> PlannedReview | None:
    """يبني PlannedReview (rank مؤقت 0) أو None إن لم تكن مستحقّة."""
    concept_id = _get(state, "concept_id")
    if not concept_id:
        raise ValueError("each state must have a non-empty concept_id")
    student_id = _get(state, "student_id")
    stability = max(0.1, float(_get(state, "fsrs_stability", 1.0) or 1.0))
    difficulty = max(1.0, min(10.0, float(_get(state, "fsrs_difficulty", 5.0) or 5.0)))
    raw_due = _get(state, "next_review_due")
    due_dt = _parse_dt(raw_due)
    reasons: list[str] = []

    # --- بطاقة جديدة: لم تُراجَع قط (نفس دلالة get_due_concepts) ---
    if raw_due is None:
        return PlannedReview(
            rank=0,
            concept_id=str(concept_id),
            student_id=student_id,
            score=cfg.new_card_score,
            bucket="new",
            retrievability=None,
            overdue_days=0.0,
            stability=stability,
            difficulty=difficulty,
            next_review_due=None,
            is_new=True,
            estimated_minutes=cfg.minutes_per_review,
            reasons=("new_card_never_reviewed",),
            state=state,
        )

    # --- تاريخ تالف: يُعامل كمستحقّ (سلوك get_due_concepts الحالي) مع تنبيه ---
    if due_dt is None:
        reasons.append("invalid_due_date_treated_as_due")
        due_dt = now

    overdue_days = (now - due_dt).total_seconds() / 86400.0
    if overdue_days < -include_upcoming_days:
        return None  # ليست مستحقّة بعد، وخارج أفق القادم المطلوب

    # --- الزمن المنقضي منذ آخر مراجعة لحساب R ---
    last_dt = _parse_dt(
        _get(state, "last_review_at") or _get(state, "last_reviewed_at")
    )
    if last_dt is not None:
        elapsed = max(0.0, (now - last_dt).total_seconds() / 86400.0)
    else:
        # تقدير: الموعد حُسب أصلًا كـ interval عند الاحتفاظ المستهدف
        # interval = 9S(1/R_target - 1)  (نفس get_optimal_interval)
        interval = 9.0 * stability * (1.0 / cfg.desired_retention - 1.0)
        elapsed = max(0.0, interval + overdue_days)
        reasons.append("elapsed_estimated_from_due_date")

    r = retrievability(stability, elapsed)

    # --- مكوّنات الدرجة ---
    risk = min(1.0, (1.0 - r) / 0.5)
    overdue_norm = 1.0 - math.exp(-max(0.0, overdue_days) / stability)
    difficulty_norm = (difficulty - 1.0) / 9.0
    mastery = _get(state, "bkt_p_mastery")
    if mastery is None:
        mastery_gap = 0.5  # محايد: لا نكافئ ولا نعاقب لغياب BKT
    else:
        mastery_gap = 1.0 - max(0.0, min(1.0, float(mastery)))
        if mastery_gap >= 0.7:
            reasons.append("low_bkt_mastery")
    score = (
        100.0
        * (
            cfg.weight_risk * risk
            + cfg.weight_overdue * overdue_norm
            + cfg.weight_difficulty * difficulty_norm
            + cfg.weight_mastery_gap * mastery_gap
        )
        / cfg._weight_sum
    )

    if overdue_days < 0:
        bucket = "upcoming"
        reasons.append("due_within_horizon")
    elif r < cfg.critical_retrievability:
        bucket = "critical"
        reasons.append("retrievability_below_critical")
    elif overdue_days >= 1.0:
        bucket = "overdue"
    else:
        bucket = "due"
    if overdue_days >= 1.0:
        reasons.append(f"overdue_{overdue_days:.1f}_days")
    if difficulty >= 8.0:
        reasons.append("high_fsrs_difficulty")

    return PlannedReview(
        rank=0,
        concept_id=str(concept_id),
        student_id=student_id,
        score=score,
        bucket=bucket,
        retrievability=r,
        overdue_days=overdue_days,
        stability=stability,
        difficulty=difficulty,
        next_review_due=due_dt.isoformat(),
        is_new=False,
        estimated_minutes=cfg.minutes_per_review,
        reasons=tuple(reasons),
        state=state,
    )


def _ranked(
    states: Iterable[Any],
    now: datetime,
    cfg: PlannerConfig,
    include_upcoming_days: float,
    student_id: str | None,
    dedupe: bool,
) -> tuple[list[PlannedReview], int]:
    scored: list[PlannedReview] = []
    for state in states:
        if student_id is not None and _get(state, "student_id") != student_id:
            continue
        item = _score_one(state, now, cfg, include_upcoming_days)
        if item is not None:
            scored.append(item)

    duplicates_dropped = 0
    if dedupe:
        best: dict[tuple[str | None, str], PlannedReview] = {}
        for item in scored:
            key = (item.student_id, item.concept_id)
            if key not in best or item.score > best[key].score:
                if key in best:
                    duplicates_dropped += 1
                best[key] = item
            else:
                duplicates_dropped += 1
        scored = list(best.values())

    # ترتيب حتمي: الدرجة تنازليًا، ثم الأقدم موعدًا، ثم concept_id أبجديًا.
    # الجديد (بلا موعد) بعد المؤرَّخ عند تساوي الدرجة.
    scored.sort(
        key=lambda i: (
            -i.score,
            i.next_review_due is None,
            i.next_review_due or "",
            i.concept_id,
        )
    )
    return scored, duplicates_dropped


def _with_ranks(
    items: Sequence[PlannedReview], start: int = 1
) -> tuple[PlannedReview, ...]:
    from dataclasses import replace

    return tuple(replace(item, rank=start + idx) for idx, item in enumerate(items))


# --------------------------------------------------------------------------- #
# الواجهة العامة
# --------------------------------------------------------------------------- #
def get_due_reviews(
    states: Iterable[Any],
    *,
    now: datetime | None = None,
    limit: int | None = None,
    config: PlannerConfig | None = None,
    student_id: str | None = None,
    include_upcoming_days: float = 0.0,
    dedupe: bool = True,
) -> list[PlannedReview]:
    """المستحقّ الآن، مرتّبًا بالأولوية (الأخطر نسيانًا أولًا).

    بديل مرتّب عن ``FSRSScheduler.get_due_concepts``: مرّر كل الحالات
    (لا حاجة لتصفية مسبقة) واحصل على قائمة جاهزة للعرض/الجلسة.
    ``include_upcoming_days>0`` يضمّ ما يستحقّ خلال ذلك الأفق (bucket
    "upcoming") — مفيد لعرض «قادم غدًا» دون خلطه بالمستحقّ.
    لا يُعدَّل أي إدخال.
    """
    if limit is not None and limit < 0:
        raise ValueError("limit must be >= 0")
    if include_upcoming_days < 0:
        raise ValueError("include_upcoming_days must be >= 0")
    cfg = config or PlannerConfig()
    moment = _parse_dt(now) or datetime.now(UTC)
    ranked, _ = _ranked(states, moment, cfg, include_upcoming_days, student_id, dedupe)
    if limit is not None:
        ranked = ranked[:limit]
    return list(_with_ranks(ranked))


def plan_session(
    states: Iterable[Any],
    *,
    now: datetime | None = None,
    limit: int | None = None,
    max_new: int | None = None,
    max_minutes: float | None = None,
    config: PlannerConfig | None = None,
    student_id: str | None = None,
    dedupe: bool = True,
) -> DueReviewPlan:
    """جلسة مراجعة ضمن حدود واقعية: عدد أقصى و/أو زمن و/أو بطاقات جديدة.

    يأخذ الأعلى أولوية أولًا؛ ما لا يتّسع يذهب إلى ``deferred`` مرتّبًا
    (لا يضيع ولا يُعاد حسابه غدًا من الصفر). بطاقة واحدة على الأقل
    تدخل الجلسة حتى لو تجاوزت max_minutes وحدها، حتى لا تتعطّل الجلسة.
    """
    if limit is not None and limit < 0:
        raise ValueError("limit must be >= 0")
    if max_new is not None and max_new < 0:
        raise ValueError("max_new must be >= 0")
    if max_minutes is not None and max_minutes <= 0:
        raise ValueError("max_minutes must be > 0")
    cfg = config or PlannerConfig()
    moment = _parse_dt(now) or datetime.now(UTC)
    ranked, duplicates_dropped = _ranked(states, moment, cfg, 0.0, student_id, dedupe)

    items: list[PlannedReview] = []
    deferred: list[PlannedReview] = []
    new_taken = 0
    minutes = 0.0
    for item in ranked:
        fits = (
            (limit is None or len(items) < limit)
            and (not item.is_new or max_new is None or new_taken < max_new)
            and (
                max_minutes is None
                or not items
                or minutes + item.estimated_minutes <= max_minutes
            )
        )
        if fits:
            items.append(item)
            minutes += item.estimated_minutes
            new_taken += int(item.is_new)
        else:
            deferred.append(item)

    buckets: dict[str, int] = {}
    for item in ranked:
        buckets[item.bucket] = buckets.get(item.bucket, 0) + 1
    summary = {
        "due_total": len(ranked),
        "session_count": len(items),
        "deferred_count": len(deferred),
        "new_in_session": new_taken,
        "estimated_minutes": round(minutes, 1),
        "buckets": buckets,
        "duplicates_dropped": duplicates_dropped,
        "generated_at": moment.isoformat(),
    }
    return DueReviewPlan(
        items=_with_ranks(items),
        deferred=_with_ranks(deferred, start=len(items) + 1),
        summary=summary,
    )
