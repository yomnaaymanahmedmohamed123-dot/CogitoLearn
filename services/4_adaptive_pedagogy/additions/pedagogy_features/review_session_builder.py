"""
Feature 3 — Workload-aware FSRS review-session builder.
========================================================
What the original Service 4 already does: ``FSRSScheduler.get_due_concepts``
returns every due concept as a flat list, and ``FSRS5Scheduler`` can
forecast due *counts* per day.  Neither answers the student's actual
question: "I have 15 minutes today — what exactly should I review, in
what order, and what can safely wait?"

What this feature adds (new logic, same FSRS-5/BKT engines):

* **Priority scoring per due concept** combining four signals already in
  the system: FSRS-5 retrievability right now (how much is about to be
  forgotten), BKT mastery gap, diagnosed-misconception risk (from
  ``AdvancedErrorDiagnoser`` risk scores, passed in as a map), and how
  overdue the review is.
* **Time-budgeted greedy packing**: estimated seconds per item grow with
  FSRS difficulty; items are packed by priority until the budget fills.
  The remainder is *deferred explicitly* with a suggested date spread
  over the coming days at the same daily capacity, instead of silently
  piling up — plus a 7-day workload forecast (existing
  ``forecast_workload``) so the deferral cost is visible.
* **Interleaving**: adjacent items never repeat the same concept when an
  alternative exists (spacing/interleaving effect), without changing the
  selected set.
* **Write-back**: ``apply_results`` pushes the student's ratings through
  the existing ``FSRS5Scheduler.review_card`` + ``BKTUpdater`` so the
  session closes the loop into the same ``StudentConceptMastery``
  contracts the coordinator stores.

Integration points (all pre-existing, unmodified):
``common.contracts.StudentConceptMastery``,
``fsrs_scheduler.fsrs5_optimizer.FSRS5Scheduler``,
``bkt_engine.bkt_updater.BKTUpdater``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta

from _bootstrap import ensure_service4_on_path
from pydantic import BaseModel, Field

ensure_service4_on_path()

from bkt_engine.bkt_updater import BKTUpdater
from common.contracts import StudentConceptMastery
from fsrs_scheduler.fsrs5_optimizer import FSRS5Scheduler

logger = logging.getLogger(__name__)

# Priority weights (sum to 1.0).  Forgetting risk dominates: a review that
# arrives after the memory is gone costs a full re-learn.
W_FORGETTING = 0.45
W_MASTERY_GAP = 0.25
W_MISCONCEPTION_RISK = 0.20
W_OVERDUE = 0.10
OVERDUE_SATURATION_DAYS = 14.0


class ReviewSessionItem(BaseModel):
    """One scheduled review: priority, retrievability, time estimate."""

    concept_id: str
    priority: float
    retrievability_now: float  # FSRS-5 R(elapsed, stability)
    mastery: float
    mastery_class: str
    days_overdue: float
    estimated_seconds: int
    reason_ar: str


class DeferredReview(BaseModel):
    """A review pushed past today, with suggested date and Arabic reason."""

    concept_id: str
    priority: float
    suggested_date: str  # ISO date
    reason_ar: str


class ReviewSession(BaseModel):
    """Today's review plan within the minute budget, plus deferrals."""

    student_id: str
    generated_at: str
    budget_minutes: float
    total_estimated_minutes: float
    over_budget: bool  # True only if 1 item alone exceeds budget
    items: list[ReviewSessionItem] = Field(default_factory=list)
    deferred: list[DeferredReview] = Field(default_factory=list)
    due_total: int = 0
    expected_retention_gain: float = 0.0  # mean (1 - R) recovered by items
    forecast_next_7_days: int = 0  # FSRS-5 forecast_workload total


def _parse_due(state: StudentConceptMastery) -> datetime | None:
    if not state.next_review_due:
        return None
    try:
        dt = datetime.fromisoformat(state.next_review_due)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _interleave(items: list[ReviewSessionItem]) -> list[ReviewSessionItem]:
    """Reorder so no two adjacent items share a concept, if avoidable."""
    remaining = list(items)
    ordered: list[ReviewSessionItem] = []
    while remaining:
        pick = 0
        if ordered and remaining[0].concept_id == ordered[-1].concept_id:
            for i, cand in enumerate(remaining):
                if cand.concept_id != ordered[-1].concept_id:
                    pick = i
                    break
        ordered.append(remaining.pop(pick))
    return ordered


class ReviewSessionBuilder:
    """Builds today's time-boxed review queue from mastery states."""

    def __init__(
        self,
        fsrs5: FSRS5Scheduler | None = None,
        bkt: BKTUpdater | None = None,
    ) -> None:
        self.fsrs5 = fsrs5 or FSRS5Scheduler()
        self.bkt = bkt or BKTUpdater()

    # -- per-concept signals -------------------------------------------------
    def _signals(
        self,
        state: StudentConceptMastery,
        now: datetime,
        misconception_risk: Mapping[str, float],
    ) -> ReviewSessionItem | None:
        """Priority item for ``state`` if due, else None (not yet due)."""
        due_dt = _parse_due(state)
        if due_dt is not None and due_dt > now:
            return None  # scheduled in the future: not today's problem
        days_overdue = (
            max(0.0, (now - due_dt).total_seconds() / 86400.0)
            if due_dt is not None
            else 0.0
        )
        stability = max(0.1, float(state.fsrs_stability))
        # Elapsed since last review ≈ scheduled interval + overdue time.
        interval = self.fsrs5.interval_for_retention(
            stability, self.fsrs5.desired_retention
        )
        retrievability = self.fsrs5.retrievability(interval + days_overdue, stability)
        mastery = float(state.bkt_p_mastery)
        risk = float(misconception_risk.get(state.concept_id, 0.0))
        risk = max(0.0, min(1.0, risk))
        priority = (
            W_FORGETTING * (1.0 - retrievability)
            + W_MASTERY_GAP * (1.0 - mastery)
            + W_MISCONCEPTION_RISK * risk
            + W_OVERDUE * min(days_overdue / OVERDUE_SATURATION_DAYS, 1.0)
        )
        # Harder cards take longer to review: difficulty 1..10 -> 54..135 s.
        difficulty = max(1.0, min(10.0, float(state.fsrs_difficulty)))
        estimated_seconds = round(45 + 9 * difficulty)  # round(float) -> int

        reasons = []
        if retrievability < 0.75:
            reasons.append(f"احتمال الاسترجاع منخفض ({retrievability:.0%})")
        if days_overdue >= 1:
            reasons.append(f"متأخرة {days_overdue:.0f} يوم عن موعدها")
        if mastery < 0.5:
            reasons.append(f"إتقان منخفض ({mastery:.0%})")
        if risk >= 0.4:
            reasons.append("مفهوم خاطئ مشخّص عالي الخطورة")
        reason_ar = "؛ ".join(reasons) or "مراجعة مستحقة للحفاظ على التثبيت"

        return ReviewSessionItem(
            concept_id=state.concept_id,
            priority=round(priority, 4),
            retrievability_now=round(retrievability, 4),
            mastery=mastery,
            mastery_class=self.bkt.classify_mastery(mastery),
            days_overdue=round(days_overdue, 2),
            estimated_seconds=estimated_seconds,
            reason_ar=reason_ar,
        )

    # -- session construction --------------------------------------------------
    def build(
        self,
        student_id: str,
        states: Sequence[StudentConceptMastery],
        budget_minutes: float = 20.0,
        now: datetime | None = None,
        misconception_risk: Mapping[str, float] | None = None,
    ) -> ReviewSession:
        """Build today's review session from mastery states and a time budget."""
        if budget_minutes <= 0:
            raise ValueError("budget_minutes must be > 0")
        now = now or datetime.now(UTC)
        risk_map = misconception_risk or {}

        candidates = [
            item
            for s in states
            if (item := self._signals(s, now, risk_map)) is not None
        ]
        candidates.sort(key=lambda i: i.priority, reverse=True)

        budget_seconds = budget_minutes * 60.0
        selected: list[ReviewSessionItem] = []
        deferred_items: list[ReviewSessionItem] = []
        used = 0.0
        for item in candidates:
            if used + item.estimated_seconds <= budget_seconds or not selected:
                selected.append(item)
                used += item.estimated_seconds
            else:
                deferred_items.append(item)

        # Spread deferred work over coming days at the same daily capacity
        # (at least one item/day so the queue always drains).
        deferred: list[DeferredReview] = []
        day_offset, day_used = 1, 0.0
        for item in deferred_items:
            if day_used > 0 and day_used + item.estimated_seconds > budget_seconds:
                day_offset += 1
                day_used = 0.0
            day_used += item.estimated_seconds
            deferred.append(
                DeferredReview(
                    concept_id=item.concept_id,
                    priority=item.priority,
                    suggested_date=(now + timedelta(days=day_offset))
                    .date()
                    .isoformat(),
                    reason_ar="تجاوزت ميزانية وقت اليوم؛ أُجّلت مع الحفاظ على أولويتها.",
                )
            )

        selected = _interleave(selected)
        forecast = self.fsrs5.forecast_workload(
            list(states), horizon_days=7, start_date=now
        )
        gain = (
            sum(1.0 - i.retrievability_now for i in selected) / len(selected)
            if selected
            else 0.0
        )
        return ReviewSession(
            student_id=student_id,
            generated_at=now.isoformat(),
            budget_minutes=budget_minutes,
            total_estimated_minutes=round(used / 60.0, 2),
            over_budget=used > budget_seconds,
            items=selected,
            deferred=deferred,
            due_total=len(candidates),
            expected_retention_gain=round(gain, 4),
            forecast_next_7_days=sum(int(d["due_count"]) for d in forecast),
        )

    # -- write-back -------------------------------------------------------------
    def apply_results(
        self,
        states_by_concept: Mapping[str, StudentConceptMastery],
        ratings: Mapping[str, int],
        now: datetime | None = None,
        days_elapsed_by_concept: Mapping[str, float] | None = None,
    ) -> dict[str, StudentConceptMastery]:
        """Close the loop: FSRS-5 reschedule + BKT update per rating.

        Rating semantics match the coordinator: 1=Again, 2=Hard, 3=Good,
        4=Easy.  BKT counts rating >= 2 as a successful recall (Hard is
        still a recall), rating 1 as a lapse.
        """
        now = now or datetime.now(UTC)
        elapsed_map = days_elapsed_by_concept or {}
        updated: dict[str, StudentConceptMastery] = {}
        for concept_id, rating in ratings.items():
            if concept_id not in states_by_concept:
                raise KeyError(f"unknown concept_id {concept_id!r}")
            state = states_by_concept[concept_id]
            due_dt = _parse_due(state)
            if concept_id in elapsed_map:
                elapsed = float(elapsed_map[concept_id])
            elif due_dt is not None:
                interval = self.fsrs5.interval_for_retention(
                    max(0.1, state.fsrs_stability), self.fsrs5.desired_retention
                )
                overdue = max(0.0, (now - due_dt).total_seconds() / 86400.0)
                elapsed = interval + overdue
            else:
                elapsed = 1.0
            rescheduled = self.fsrs5.review_card(
                state, rating=rating, days_elapsed=elapsed, review_date=now
            )
            updated[concept_id] = self.bkt.update_mastery(
                rescheduled, is_correct=rating >= 2
            )
        return updated
