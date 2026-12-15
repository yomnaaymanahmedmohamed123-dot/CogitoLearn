"""
Forgetting-Aware BKT x FSRS for CogitoLearn (addition add01).
==============================================================
Standard BKT (``bkt_engine/bkt_updater.py``) only moves mastery when the
student answers; between sessions ``bkt_p_mastery`` stays frozen even
though FSRS retrievability decays.  This module couples the two: before
the next BKT update (or any mastery read), the stored mastery is first
discounted by the FSRS retrievability of the elapsed gap.

Model
-----
Retrievability uses the same curves already in the project:

* ``curve="fsrs5"`` (default, ``fsrs_scheduler/fsrs5_optimizer.py``):
  ``R(t, S) = (1 + (19/81) * t / S) ** -0.5``
* ``curve="fsrs45"`` (``fsrs_scheduler/memory_optimizer.py``):
  ``R(t, S) = (1 + t / (9 * S)) ** -1``

Effective (decayed) mastery::

    p_eff = p_floor + (p_mastery - p_floor) * R(t, S) ** kappa

with ``p_floor`` the prior-like floor mastery decays toward (never
below it, never above the stored value) and ``kappa`` in [0, 1] the
coupling strength (``kappa=0`` disables decay, ``kappa=1`` applies the
full retrievability discount).  A stored mastery at or below the floor
is left unchanged: forgetting must never *raise* mastery.

Contracts mirror ``common/contracts.py:StudentConceptMastery`` field
names so a decayed state drops into the existing coordinator flow.
Pydantic v2 is used when importable (project style); otherwise the
same contracts fall back to validated dataclasses.  Set
``COGITOLEARN_FORCE_DATACLASSES=1`` to exercise the fallback.

This module is self-contained: it imports nothing from the original
project and mutates nothing.  ``decay_state`` returns a new state in
which only ``bkt_p_mastery`` changed; the ``fsrs_*`` fields stay owned
by the FSRS scheduler.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from typing import Literal

__all__ = [
    "HAS_PYDANTIC",
    "ForgettingBKTConfig",
    "ForgettingDecayResult",
    "MasteryState",
    "classify_mastery",
    "days_between",
    "decay_state",
    "effective_mastery",
    "predict_correct_probability",
    "retrievability",
]

try:
    if os.environ.get("COGITOLEARN_FORCE_DATACLASSES") == "1":
        raise ImportError("dataclass fallback forced by environment")
    from pydantic import BaseModel, Field

    HAS_PYDANTIC = True
except ImportError:  # pragma: no cover - exercised via subprocess test
    HAS_PYDANTIC = False

Curve = Literal["fsrs5", "fsrs45"]
MasteryClass = Literal["MASTERED", "LEARNING", "UNLEARNED"]

# FSRS-5 constants, identical to fsrs5_optimizer.py / config.py usage.
_FSRS5_FACTOR = 19.0 / 81.0
_FSRS5_DECAY = -0.5


# ----------------------------------------------------------------------
# Contracts (pydantic v2 when available, validated dataclasses else)
# ----------------------------------------------------------------------
if HAS_PYDANTIC:

    class ForgettingBKTConfig(BaseModel):
        """Tunables for the forgetting coupling."""

        p_floor: float = Field(
            0.15,
            ge=0.0,
            le=1.0,
            description="Floor mastery decays toward (BKT prior P(L0) by default)",
        )
        kappa: float = Field(
            1.0,
            ge=0.0,
            le=1.0,
            description="Coupling strength: 0 disables decay, 1 = full R discount",
        )
        curve: Curve = "fsrs5"
        mastery_threshold: float = Field(0.95, ge=0.0, le=1.0)
        learning_threshold: float = Field(0.50, ge=0.0, le=1.0)

    class MasteryState(BaseModel):
        """Mirror of common.contracts.StudentConceptMastery (+ last_review_at)."""

        student_id: str
        concept_id: str
        bkt_p_mastery: float = Field(0.15, ge=0.0, le=1.0)
        bkt_p_slip: float = Field(0.10, ge=0.0, le=1.0)
        bkt_p_guess: float = Field(0.20, ge=0.0, le=1.0)
        bkt_p_transit: float = Field(0.15, ge=0.0, le=1.0)
        fsrs_stability: float = Field(
            1.0, gt=0.0, description="FSRS stability S, in days"
        )
        fsrs_difficulty: float = Field(5.0, ge=1.0, le=10.0)
        next_review_due: str | None = None
        # NOT in the current contract: needed to measure the real gap.
        # See README "fsrs fields" -- next_review_due is a due date,
        # not the time of the last review.
        last_review_at: str | None = None
        diagnosed_misconceptions: list[str] = Field(default_factory=list)

    class ForgettingDecayResult(BaseModel):
        """Audit record of one decay application (for logs / reports)."""

        student_id: str
        concept_id: str
        days_elapsed: float = Field(..., ge=0.0)
        retrievability: float = Field(..., ge=0.0, le=1.0)
        mastery_before: float = Field(..., ge=0.0, le=1.0)
        mastery_after: float = Field(..., ge=0.0, le=1.0)
        decay_amount: float = Field(..., ge=0.0)
        classification_before: MasteryClass
        classification_after: MasteryClass

else:  # pragma: no cover - exercised via subprocess test
    from dataclasses import dataclass, field

    def _check(name: str, value: float, lo: float, hi: float) -> None:
        if not (lo <= value <= hi):
            raise ValueError(f"{name}={value} outside [{lo}, {hi}]")

    @dataclass(frozen=True)
    class ForgettingBKTConfig:  # type: ignore[no-redef]
        """Decay parameters: floor, coupling kappa, curve, class thresholds (dataclass fallback)."""

        p_floor: float = 0.15
        kappa: float = 1.0
        curve: Curve = "fsrs5"
        mastery_threshold: float = 0.95
        learning_threshold: float = 0.50

        def __post_init__(self) -> None:
            _check("p_floor", self.p_floor, 0.0, 1.0)
            _check("kappa", self.kappa, 0.0, 1.0)
            _check("mastery_threshold", self.mastery_threshold, 0.0, 1.0)
            _check("learning_threshold", self.learning_threshold, 0.0, 1.0)
            if self.curve not in ("fsrs5", "fsrs45"):
                raise ValueError(f"curve={self.curve!r} must be 'fsrs5' or 'fsrs45'")

    @dataclass(frozen=True)
    class MasteryState:  # type: ignore[no-redef]
        """Mirror of common.contracts.StudentConceptMastery (+ last_review_at) (dataclass fallback)."""

        student_id: str
        concept_id: str
        bkt_p_mastery: float = 0.15
        bkt_p_slip: float = 0.10
        bkt_p_guess: float = 0.20
        bkt_p_transit: float = 0.15
        fsrs_stability: float = 1.0
        fsrs_difficulty: float = 5.0
        next_review_due: str | None = None
        last_review_at: str | None = None
        diagnosed_misconceptions: list[str] = field(default_factory=list)

        def __post_init__(self) -> None:
            for name in ("bkt_p_mastery", "bkt_p_slip", "bkt_p_guess", "bkt_p_transit"):
                _check(name, getattr(self, name), 0.0, 1.0)
            if self.fsrs_stability <= 0.0:
                raise ValueError(f"fsrs_stability={self.fsrs_stability} must be > 0")
            _check("fsrs_difficulty", self.fsrs_difficulty, 1.0, 10.0)

    @dataclass(frozen=True)
    class ForgettingDecayResult:  # type: ignore[no-redef]
        """Audit record of one decay application, for logs / reports (dataclass fallback)."""

        student_id: str
        concept_id: str
        days_elapsed: float
        retrievability: float
        mastery_before: float
        mastery_after: float
        decay_amount: float
        classification_before: MasteryClass
        classification_after: MasteryClass

        def __post_init__(self) -> None:
            if self.days_elapsed < 0.0:
                raise ValueError("days_elapsed must be >= 0")
            _check("retrievability", self.retrievability, 0.0, 1.0)
            _check("mastery_before", self.mastery_before, 0.0, 1.0)
            _check("mastery_after", self.mastery_after, 0.0, 1.0)
            if self.decay_amount < 0.0:
                raise ValueError("decay_amount must be >= 0")


# ----------------------------------------------------------------------
# Core math
# ----------------------------------------------------------------------
def retrievability(
    days_elapsed: float, stability: float, curve: Curve = "fsrs5"
) -> float:
    """FSRS probability of recall R(t, S) after ``days_elapsed`` days."""
    if days_elapsed < 0.0:
        raise ValueError(f"days_elapsed={days_elapsed} must be >= 0")
    if stability <= 0.0:
        raise ValueError(f"stability={stability} must be > 0")
    if days_elapsed == 0.0:
        return 1.0
    if curve == "fsrs5":
        r = (1.0 + _FSRS5_FACTOR * days_elapsed / stability) ** _FSRS5_DECAY
    elif curve == "fsrs45":
        r = (1.0 + days_elapsed / (9.0 * stability)) ** -1.0
    else:
        raise ValueError(f"curve={curve!r} must be 'fsrs5' or 'fsrs45'")
    return float(max(0.0, min(1.0, r)))


def classify_mastery(
    p_mastery: float, config: ForgettingBKTConfig | None = None
) -> MasteryClass:
    """Same thresholds as BKTUpdater.classify_mastery (0.95 / 0.50)."""
    cfg = config or ForgettingBKTConfig()
    if p_mastery >= cfg.mastery_threshold:
        return "MASTERED"
    if p_mastery >= cfg.learning_threshold:
        return "LEARNING"
    return "UNLEARNED"


def effective_mastery(
    state: MasteryState, days_elapsed: float, config: ForgettingBKTConfig | None = None
) -> float:
    """Mastery discounted by forgetting over the gap. Pure; no mutation.

    Guarantees: ``p_floor <= p_eff <= p_mastery`` when
    ``p_mastery > p_floor``; unchanged when ``p_mastery <= p_floor``,
    when ``days_elapsed == 0``, or when ``kappa == 0``; strictly
    decreasing in ``days_elapsed`` otherwise.
    """
    cfg = config or ForgettingBKTConfig()
    p = float(state.bkt_p_mastery)
    if p <= cfg.p_floor or cfg.kappa == 0.0 or days_elapsed == 0.0:
        # Still validate the gap so bad inputs fail loudly.
        retrievability(days_elapsed, state.fsrs_stability, cfg.curve)
        return p
    r = retrievability(days_elapsed, state.fsrs_stability, cfg.curve)
    p_eff = cfg.p_floor + (p - cfg.p_floor) * (r**cfg.kappa)
    return float(max(cfg.p_floor, min(p, p_eff)))


def _copy_state(state: MasteryState, **updates) -> MasteryState:
    if HAS_PYDANTIC:
        return state.model_copy(update=updates)  # type: ignore[attr-defined]
    from dataclasses import replace

    return replace(state, **updates)  # type: ignore[arg-type]


def decay_state(
    state: MasteryState, days_elapsed: float, config: ForgettingBKTConfig | None = None
) -> tuple[MasteryState, ForgettingDecayResult]:
    """Return ``(decayed_state, audit_result)``; ``state`` is untouched.

    Only ``bkt_p_mastery`` changes.  Apply exactly once per gap (see
    README double-decay guard): either persist the decayed state and
    stamp ``last_review_at`` at response time, or use
    :func:`effective_mastery` for read-only views without persisting.
    """
    cfg = config or ForgettingBKTConfig()
    r = retrievability(days_elapsed, state.fsrs_stability, cfg.curve)
    p_after = effective_mastery(state, days_elapsed, cfg)
    decayed = _copy_state(state, bkt_p_mastery=round(p_after, 4))
    result = ForgettingDecayResult(
        student_id=state.student_id,
        concept_id=state.concept_id,
        days_elapsed=float(days_elapsed),
        retrievability=round(r, 6),
        mastery_before=float(state.bkt_p_mastery),
        mastery_after=round(p_after, 4),
        decay_amount=round(float(state.bkt_p_mastery) - p_after, 4),
        classification_before=classify_mastery(state.bkt_p_mastery, cfg),
        classification_after=classify_mastery(p_after, cfg),
    )
    return decayed, result


def days_between(last_review_at: str | None, now: datetime | None = None) -> float:
    """Elapsed days since an ISO-8601 ``last_review_at`` (0.0 if unknown).

    Naive timestamps are read as UTC (the coordinator writes
    ``datetime.now(timezone.utc).isoformat()``).  A future timestamp
    (clock skew) clamps to 0.0 rather than raising.
    """
    if not last_review_at:
        return 0.0
    last = datetime.fromisoformat(last_review_at)
    if last.tzinfo is None:
        last = last.replace(tzinfo=UTC)
    current = now or datetime.now(UTC)
    if current.tzinfo is None:
        current = current.replace(tzinfo=UTC)
    return max(0.0, (current - last).total_seconds() / 86400.0)


def predict_correct_probability(
    state: MasteryState,
    days_elapsed: float = 0.0,
    config: ForgettingBKTConfig | None = None,
) -> float:
    """P(correct) = p_eff*(1-slip) + (1-p_eff)*guess, after forgetting.

    Same emission formula as ``BKTUpdater.predict_correct_probability``,
    evaluated at the decayed mastery instead of the frozen one.
    """
    p_eff = effective_mastery(state, days_elapsed, config)
    p_correct = p_eff * (1.0 - state.bkt_p_slip) + (1.0 - p_eff) * state.bkt_p_guess
    return float(max(0.001, min(0.999, p_correct)))
