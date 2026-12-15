"""
Confidence calibration for CogitoLearn (addition add04).
========================================================

Idea
----
Before the correct answer is revealed, the student states how confident
they are (0..1).  Pairing that self-report with the binary outcome gives
three things the current BKT-only pipeline cannot see:

1. **Calibration quality** of the student's self-assessment, measured with
   the Brier score and the Expected Calibration Error (ECE), plus a
   reliability-bin table (mean confidence vs. observed accuracy per bin).
2. **Quadrants** that matter pedagogically: confident-and-wrong
   (a likely misconception / slip) vs. unconfident-and-correct
   (a likely guess), etc.
3. **Personalised BKT emission parameters** ``p_slip`` / ``p_guess`` per
   student, estimated from confidence-weighted evidence and shrunk toward
   the project defaults (``p_slip=0.10``, ``p_guess=0.20`` — the same
   defaults used by ``BKTUpdater`` / ``StudentConceptMastery``) with a
   Beta-style prior, so a handful of answers cannot swing the parameters.

Design constraints
------------------
* Standard library only; no dependency on the simulator code, so this file
  can be dropped next to ``bkt_engine/`` unchanged (see README.md).
* Nothing here claims empirical results: every number is computed from
  records the caller supplies.  Defaults and thresholds below are design
  choices, documented as such, not findings.
* Confidence MUST be collected before the answer/feedback is shown;
  a confidence reported after reveal is not a prediction and would make
  Brier/ECE meaningless.  Enforcing that ordering is the caller's job
  (the UI flow in README.md shows where).

Definitions
-----------
Brier score (lower is better, 0 = perfect, 1 = worst)::

    BS = mean( (confidence - outcome)^2 ),  outcome in {0, 1}

Expected Calibration Error with ``n_bins`` equal-width bins over [0, 1]
(lower is better, 0 = perfectly calibrated)::

    ECE = sum_b ( |B_b| / N ) * | accuracy(B_b) - mean_confidence(B_b) |

Maximum Calibration Error (MCE) is the largest per-bin gap.
Overconfidence gap = mean_confidence - accuracy (positive = overconfident).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "DEFAULT_P_GUESS",
    "DEFAULT_P_SLIP",
    "CalibrationReport",
    "ConfidenceRecord",
    "PersonalizedBKTParams",
    "ReliabilityBin",
    "brier_score",
    "calibration_report",
    "expected_calibration_error",
    "maximum_calibration_error",
    "normalize_confidence",
    "personalize_slip_guess",
    "recalibrate",
    "reliability_bins",
]

#: Project defaults, matching BKTUpdater / StudentConceptMastery.
DEFAULT_P_SLIP = 0.10
DEFAULT_P_GUESS = 0.20

_EPS = 1e-12


# --------------------------------------------------------------------------- #
# Records and input normalisation
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ConfidenceRecord:
    """One answered item with a pre-reveal confidence self-report.

    Attributes:
        confidence: Student's stated probability that their answer is
            correct, in [0, 1], collected BEFORE feedback is shown.
        correct: Whether the answer was actually correct.
        p_mastery: BKT mastery estimate for the concept *before* this item
            (``bkt_p_mastery``), in [0, 1].  Optional; when omitted a
            neutral 0.5 is used by :func:`personalize_slip_guess`, which
            weakens (but does not break) the slip/guess attribution.
        student_id / concept_id: Optional identifiers, carried through for
            grouping by the caller; not used in the maths.
    """

    confidence: float
    correct: bool
    p_mastery: float | None = None
    student_id: str | None = None
    concept_id: str | None = None

    def __post_init__(self) -> None:
        _check_probability("confidence", self.confidence)
        if not isinstance(self.correct, bool):
            raise ValueError(  # noqa: TRY004 -- ValueError is the tested public contract
                f"correct must be bool, got {type(self.correct).__name__}"
            )
        if self.p_mastery is not None:
            _check_probability("p_mastery", self.p_mastery)

    @property
    def outcome(self) -> float:
        """Observed outcome as 1.0 (correct) or 0.0 (wrong), for Brier-style maths."""
        return 1.0 if self.correct else 0.0


def _check_probability(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(  # noqa: TRY004 -- ValueError is the tested public contract
            f"{name} must be a number in [0, 1], got {value!r}"
        )
    if math.isnan(float(value)) or not (0.0 <= float(value) <= 1.0):
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")


def normalize_confidence(value: float, scale: str = "fraction") -> float:
    """Convert a raw UI confidence value to a probability in [0, 1].

    Supported scales (the mapping for ``likert5`` is a documented design
    choice, not an empirical claim — prefer a 0-100 slider when possible):

    * ``"fraction"``: already in [0, 1].
    * ``"percent"``:  in [0, 100]  (slider).
    * ``"likert5"``:  integer 1..5 mapped to 0.1 / 0.3 / 0.5 / 0.7 / 0.9
      (endpoints avoid 0 and 1, which no self-report can justify).
    """
    if scale == "fraction":
        _check_probability("confidence", value)
        return float(value)
    if scale == "percent":
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or math.isnan(float(value))
            or not (0.0 <= float(value) <= 100.0)
        ):
            raise ValueError(f"percent confidence must be in [0, 100], got {value!r}")
        return float(value) / 100.0
    if scale == "likert5":
        mapping = {1: 0.1, 2: 0.3, 3: 0.5, 4: 0.7, 5: 0.9}
        if value not in mapping:
            raise ValueError(
                f"likert5 confidence must be an integer 1..5, got {value!r}"
            )
        return mapping[value]  # type: ignore[index]
    raise ValueError(f"unknown scale {scale!r}; use 'fraction', 'percent' or 'likert5'")


def _as_records(
    records: Iterable[ConfidenceRecord | tuple[float, bool]],
) -> list[ConfidenceRecord]:
    out: list[ConfidenceRecord] = []
    for r in records:
        if isinstance(r, ConfidenceRecord):
            out.append(r)
        else:  # accept plain (confidence, correct) pairs for convenience
            conf, correct = r
            out.append(ConfidenceRecord(confidence=float(conf), correct=bool(correct)))
    if not out:
        raise ValueError("at least one confidence record is required")
    return out


# --------------------------------------------------------------------------- #
# Brier score and calibration error
# --------------------------------------------------------------------------- #
def brier_score(records: Iterable[ConfidenceRecord | tuple[float, bool]]) -> float:
    """Mean squared error between confidence and outcome, in [0, 1]."""
    recs = _as_records(records)
    return sum((r.confidence - r.outcome) ** 2 for r in recs) / len(recs)


@dataclass(frozen=True)
class ReliabilityBin:
    """One equal-width confidence bin: stated vs. observed."""

    lower: float
    upper: float
    count: int
    mean_confidence: float | None  # None when the bin is empty
    accuracy: float | None  # None when the bin is empty

    @property
    def gap(self) -> float | None:
        """|accuracy - mean_confidence| for this bin (None if empty)."""
        if self.count == 0:
            return None
        return abs(self.accuracy - self.mean_confidence)  # type: ignore[operator]


def reliability_bins(
    records: Iterable[ConfidenceRecord | tuple[float, bool]],
    n_bins: int = 10,
) -> list[ReliabilityBin]:
    """Split records into ``n_bins`` equal-width bins over [0, 1].

    Bin ``i`` covers ``[i/n_bins, (i+1)/n_bins)``; the last bin also
    includes confidence exactly 1.0.  Empty bins are returned with
    ``count=0`` and ``None`` statistics so a reliability diagram can show
    the gaps honestly instead of hiding them.
    """
    if not isinstance(n_bins, int) or isinstance(n_bins, bool) or n_bins < 1:
        raise ValueError(f"n_bins must be a positive integer, got {n_bins!r}")
    recs = _as_records(records)
    buckets: list[list[ConfidenceRecord]] = [[] for _ in range(n_bins)]
    for r in recs:
        idx = min(int(r.confidence * n_bins), n_bins - 1)
        buckets[idx].append(r)
    bins: list[ReliabilityBin] = []
    for i, bucket in enumerate(buckets):
        if bucket:
            bins.append(
                ReliabilityBin(
                    lower=i / n_bins,
                    upper=(i + 1) / n_bins,
                    count=len(bucket),
                    mean_confidence=sum(r.confidence for r in bucket) / len(bucket),
                    accuracy=sum(r.outcome for r in bucket) / len(bucket),
                )
            )
        else:
            bins.append(ReliabilityBin(i / n_bins, (i + 1) / n_bins, 0, None, None))
    return bins


def expected_calibration_error(
    records: Iterable[ConfidenceRecord | tuple[float, bool]],
    n_bins: int = 10,
) -> float:
    """ECE: count-weighted mean per-bin |accuracy - mean confidence|."""
    recs = _as_records(records)
    bins = reliability_bins(recs, n_bins=n_bins)
    return sum(
        (b.count / len(recs)) * b.gap
        for b in bins
        if b.count > 0  # type: ignore[operator]
    )


def maximum_calibration_error(
    records: Iterable[ConfidenceRecord | tuple[float, bool]],
    n_bins: int = 10,
) -> float:
    """MCE: the worst single-bin calibration gap (0.0 if all bins empty,
    which cannot happen for non-empty input)."""
    gaps = [b.gap for b in reliability_bins(records, n_bins=n_bins) if b.count > 0]
    return max(gaps) if gaps else 0.0


# --------------------------------------------------------------------------- #
# Full report
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CalibrationReport:
    """Everything the dashboard / paper table needs, from one record set."""

    n: int
    accuracy: float
    mean_confidence: float
    overconfidence_gap: float  # mean_confidence - accuracy
    brier: float
    ece: float
    mce: float
    n_bins: int
    bins: list[ReliabilityBin] = field(default_factory=list)
    # Quadrants at ``confident_threshold`` (counts, not rates).
    confident_correct: int = 0
    confident_wrong: int = 0  # misconception / slip candidates
    unconfident_correct: int = 0  # guess candidates
    unconfident_wrong: int = 0
    confident_threshold: float = 0.7

    def as_dict(self) -> dict[str, object]:
        """JSON-friendly dict (bins flattened) for logging / API responses."""
        return {
            "n": self.n,
            "accuracy": round(self.accuracy, 4),
            "mean_confidence": round(self.mean_confidence, 4),
            "overconfidence_gap": round(self.overconfidence_gap, 4),
            "brier": round(self.brier, 4),
            "ece": round(self.ece, 4),
            "mce": round(self.mce, 4),
            "n_bins": self.n_bins,
            "confident_threshold": self.confident_threshold,
            "quadrants": {
                "confident_correct": self.confident_correct,
                "confident_wrong": self.confident_wrong,
                "unconfident_correct": self.unconfident_correct,
                "unconfident_wrong": self.unconfident_wrong,
            },
            "bins": [
                {
                    "lower": round(b.lower, 4),
                    "upper": round(b.upper, 4),
                    "count": b.count,
                    "mean_confidence": None
                    if b.mean_confidence is None
                    else round(b.mean_confidence, 4),
                    "accuracy": None if b.accuracy is None else round(b.accuracy, 4),
                }
                for b in self.bins
            ],
        }


def calibration_report(
    records: Iterable[ConfidenceRecord | tuple[float, bool]],
    n_bins: int = 10,
    confident_threshold: float = 0.7,
) -> CalibrationReport:
    """Compute Brier, ECE/MCE, reliability bins and quadrant counts.

    ``confident_threshold`` only splits the quadrant counts (a record is
    "confident" when ``confidence >= threshold``); it does not affect
    Brier/ECE.  0.7 is a design choice — report whatever value was used.
    """
    _check_probability("confident_threshold", confident_threshold)
    recs = _as_records(records)
    bins = reliability_bins(recs, n_bins=n_bins)
    accuracy = sum(r.outcome for r in recs) / len(recs)
    mean_conf = sum(r.confidence for r in recs) / len(recs)
    quadrants = {"cc": 0, "cw": 0, "uc": 0, "uw": 0}
    for r in recs:
        key = ("c" if r.confidence >= confident_threshold else "u") + (
            "c" if r.correct else "w"
        )
        quadrants[key] += 1
    return CalibrationReport(
        n=len(recs),
        accuracy=accuracy,
        mean_confidence=mean_conf,
        overconfidence_gap=mean_conf - accuracy,
        brier=brier_score(recs),
        ece=sum((b.count / len(recs)) * b.gap for b in bins if b.count > 0),  # type: ignore[operator]
        mce=max((b.gap for b in bins if b.count > 0), default=0.0),  # type: ignore[arg-type]
        n_bins=n_bins,
        bins=bins,
        confident_correct=quadrants["cc"],
        confident_wrong=quadrants["cw"],
        unconfident_correct=quadrants["uc"],
        unconfident_wrong=quadrants["uw"],
        confident_threshold=confident_threshold,
    )


# --------------------------------------------------------------------------- #
# Personalised p_slip / p_guess
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PersonalizedBKTParams:
    """Per-student emission parameters with their evidence trail."""

    p_slip: float
    p_guess: float
    n_records: int
    applied: bool  # False => defaults returned (too little data)
    reason: str
    slip_evidence: float  # confidence-weighted slip-like mass
    slip_opportunity: float  # mastery-weighted denominator mass
    guess_evidence: float
    guess_opportunity: float

    def as_state_update(self) -> dict[str, float]:
        """Dict for ``StudentConceptMastery.model_copy(update=...)``,
        using the existing contract field names."""
        return {
            "bkt_p_slip": round(self.p_slip, 4),
            "bkt_p_guess": round(self.p_guess, 4),
        }


def personalize_slip_guess(
    records: Iterable[ConfidenceRecord],
    *,
    default_p_slip: float = DEFAULT_P_SLIP,
    default_p_guess: float = DEFAULT_P_GUESS,
    prior_strength: float = 20.0,
    min_records: int = 10,
    slip_bounds: tuple[float, float] = (0.01, 0.40),
    guess_bounds: tuple[float, float] = (0.01, 0.45),
) -> PersonalizedBKTParams:
    """Estimate one student's ``p_slip`` / ``p_guess`` from confidence data.

    Attribution (soft, per record, using pre-item mastery ``m`` — neutral
    0.5 when unknown — and stated confidence ``c``)::

        slip evidence    += m * c        if wrong    (knew it, sure, missed)
        slip opportunity += m            (every record)
        guess evidence   += (1-m)*(1-c)  if correct  (didn't know, unsure, hit)
        guess opportunity+= (1-m)        (every record)

    Each estimate is a Beta-prior posterior mean shrunk toward its default::

        p = (prior_strength * default + evidence)
            / (prior_strength + opportunity)

    so with no evidence the estimate is exactly the default, and it moves
    only as weighted evidence accumulates.  Results are clipped to
    ``slip_bounds`` / ``guess_bounds`` and, to keep BKT identifiable,
    ``p_slip + p_guess`` is kept below 1 by construction of the bounds
    (0.40 + 0.45 = 0.85).  Below ``min_records`` the defaults are returned
    unchanged with ``applied=False`` — personalising on a few answers
    would be noise dressed as adaptation.

    ``prior_strength`` is in units of weighted records: 20 means roughly
    twenty fully-weighted records are needed to move halfway from the
    default to the raw evidence rate.  All of these are tunable design
    choices; validate them on held-out data before claiming any benefit.
    """
    _check_probability("default_p_slip", default_p_slip)
    _check_probability("default_p_guess", default_p_guess)
    if prior_strength <= 0:
        raise ValueError(f"prior_strength must be > 0, got {prior_strength}")
    if min_records < 1:
        raise ValueError(f"min_records must be >= 1, got {min_records}")
    for name, (lo, hi) in (
        ("slip_bounds", slip_bounds),
        ("guess_bounds", guess_bounds),
    ):
        if not (0.0 < lo < hi < 1.0):
            raise ValueError(f"{name} must satisfy 0 < lo < hi < 1, got {(lo, hi)}")
    if slip_bounds[1] + guess_bounds[1] >= 1.0:
        raise ValueError(
            "slip_bounds[1] + guess_bounds[1] must be < 1 (BKT identifiability)"
        )

    recs = _as_records(records)
    slip_ev = slip_opp = guess_ev = guess_opp = 0.0
    for r in recs:
        m = 0.5 if r.p_mastery is None else r.p_mastery
        slip_opp += m
        guess_opp += 1.0 - m
        if r.correct:
            guess_ev += (1.0 - m) * (1.0 - r.confidence)
        else:
            slip_ev += m * r.confidence

    if len(recs) < min_records:
        return PersonalizedBKTParams(
            p_slip=default_p_slip,
            p_guess=default_p_guess,
            n_records=len(recs),
            applied=False,
            reason=f"only {len(recs)} record(s) < min_records={min_records}; defaults kept",
            slip_evidence=slip_ev,
            slip_opportunity=slip_opp,
            guess_evidence=guess_ev,
            guess_opportunity=guess_opp,
        )

    def _posterior(
        default: float, evidence: float, opportunity: float, bounds: tuple[float, float]
    ) -> float:
        raw = (prior_strength * default + evidence) / (prior_strength + opportunity)
        return min(max(raw, bounds[0]), bounds[1])

    return PersonalizedBKTParams(
        p_slip=_posterior(default_p_slip, slip_ev, slip_opp, slip_bounds),
        p_guess=_posterior(default_p_guess, guess_ev, guess_opp, guess_bounds),
        n_records=len(recs),
        applied=True,
        reason=f"estimated from {len(recs)} records, prior_strength={prior_strength}",
        slip_evidence=slip_ev,
        slip_opportunity=slip_opp,
        guess_evidence=guess_ev,
        guess_opportunity=guess_opp,
    )


# --------------------------------------------------------------------------- #
# Recalibration lookup
# --------------------------------------------------------------------------- #
def recalibrate(
    confidence: float,
    records: Iterable[ConfidenceRecord | tuple[float, bool]],
    n_bins: int = 10,
    prior_strength: float = 5.0,
) -> float:
    """Map a stated confidence to the historically observed accuracy of
    similar statements (the reliability bin it falls in), shrunk toward
    the stated value itself::

        (prior_strength * confidence + bin_correct)
        / (prior_strength + bin_count)

    With an empty bin this returns ``confidence`` unchanged.  Useful to
    show a student "when you say 90%, you are right about X% of the time"
    once enough history exists — X comes from their own records only.
    """
    _check_probability("confidence", confidence)
    if prior_strength < 0:
        raise ValueError(f"prior_strength must be >= 0, got {prior_strength}")
    recs = _as_records(records)
    bins = reliability_bins(recs, n_bins=n_bins)
    idx = min(int(confidence * n_bins), n_bins - 1)
    b = bins[idx]
    if b.count == 0:
        return float(confidence)
    correct_in_bin = b.accuracy * b.count  # type: ignore[operator]
    return (prior_strength * confidence + correct_in_bin) / (prior_strength + b.count)
