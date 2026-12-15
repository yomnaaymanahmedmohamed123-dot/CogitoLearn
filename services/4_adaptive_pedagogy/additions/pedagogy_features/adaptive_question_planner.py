"""
Feature 1 — Adaptive Bloom-targeted question planner.
======================================================
What the original Service 4 already does: ``MCQGenerator.generate_bloom_bank``
produces one question per Bloom level for every student alike, and the
rule-based fallback always puts the correct option first.

What this feature adds (new logic, same contracts/libraries):

* **Mastery-banded Bloom allocation** — the student's BKT mastery
  (``StudentConceptMastery.bkt_p_mastery``) selects a distribution over
  Bloom levels (zone of proximal development): a beginner gets
  REMEMBER/UNDERSTAND items, a near-master gets ANALYZE/EVALUATE items.
  An optional IRT ability estimate (theta, from ``irt_engine``) shifts the
  whole distribution one level up/down for clearly strong/weak students.
* **Misconception targeting** — generated questions whose distractors map
  to misconceptions already diagnosed for this student (ids from
  ``misconception_analyzer.pattern_library``) are flagged and reported, so
  the session deliberately re-tests the student's known weak points.
* **Deterministic option shuffling** — options are shuffled with a seeded
  RNG, fixing the correct-answer-always-first leak of the rule-based
  generator while staying reproducible in tests.
* **Expected-gain forecast** — using ``BKTUpdater`` itself, the plan
  reports P(correct) and the expected mastery gain of the session
  (probability-weighted correct/incorrect posterior), so Service 5 can
  show the student/teacher what the session is expected to achieve.

Integration points (all pre-existing, unmodified):
``common.contracts`` (PKGConcept, EvidenceSpan, MCQQuestion,
StudentConceptMastery, BloomLevel), ``bloom_engine.mcq_generator.MCQGenerator``,
``bkt_engine.bkt_updater.BKTUpdater``.  The returned questions are plain
``MCQQuestion`` contracts, so ``PedagogyCoordinator.process_mcq_response``
consumes them unchanged (covered by the integration test).
"""

from __future__ import annotations

import logging
import random
from collections.abc import Sequence

from _bootstrap import ensure_service4_on_path
from pydantic import BaseModel, Field

ensure_service4_on_path()

from bkt_engine.bkt_updater import BKTUpdater
from bloom_engine.mcq_generator import MCQGenerator
from common.contracts import (
    BloomLevel,
    EvidenceSpan,
    MCQQuestion,
    PKGConcept,
    StudentConceptMastery,
)

logger = logging.getLogger(__name__)

BLOOM_ORDER: list[BloomLevel] = [
    BloomLevel.REMEMBER,
    BloomLevel.UNDERSTAND,
    BloomLevel.APPLY,
    BloomLevel.ANALYZE,
    BloomLevel.EVALUATE,
]

# Mastery band -> Bloom distribution (weights sum to 1.0 in every band).
# Bands follow BKTUpdater.classify_mastery thresholds (0.50 / 0.95) with
# two intermediate steps so the difficulty ramp is gradual.
_MASTERY_BANDS = [
    # (upper bound exclusive, {level: weight}, rationale_ar)
    (
        0.30,
        {BloomLevel.REMEMBER: 0.6, BloomLevel.UNDERSTAND: 0.4},
        "إتقان منخفض: تثبيت التعريف والفهم قبل التطبيق.",
    ),
    (
        0.55,
        {BloomLevel.REMEMBER: 0.2, BloomLevel.UNDERSTAND: 0.4, BloomLevel.APPLY: 0.4},
        "إتقان نامٍ: فهم مع بدء التطبيق الموجّه.",
    ),
    (
        0.80,
        {BloomLevel.UNDERSTAND: 0.2, BloomLevel.APPLY: 0.4, BloomLevel.ANALYZE: 0.4},
        "إتقان متوسط-عالٍ: تطبيق وتحليل للعلاقات.",
    ),
    (
        0.95,
        {BloomLevel.APPLY: 0.2, BloomLevel.ANALYZE: 0.5, BloomLevel.EVALUATE: 0.3},
        "قريب من الإتقان: تحليل وتقييم مع تثبيت التطبيق.",
    ),
    (
        1.01,
        {BloomLevel.ANALYZE: 0.3, BloomLevel.EVALUATE: 0.7},
        "إتقان شبه كامل: تحدّي التقييم والنقد.",
    ),
]

THETA_SHIFT_THRESHOLD = 1.0  # |theta| >= 1 logit counts as clearly strong/weak


class AdaptiveAssessmentPlan(BaseModel):
    """A personalised question set plus why it looks the way it does."""

    student_id: str
    concept_id: str
    mastery_before: float
    mastery_class: str  # MASTERED | LEARNING | UNLEARNED
    irt_theta: float | None = None
    bloom_allocation: dict[str, int]  # BloomLevel value -> question count
    questions: list[MCQQuestion]
    targeted_misconceptions: list[str] = Field(default_factory=list)
    predicted_p_correct: float  # BKT P(correct) for this concept
    expected_mastery_gain: float  # E[p'] - p over one item
    rationale_ar: list[str] = Field(default_factory=list)


def _band_for(mastery: float):
    for upper, weights, rationale in _MASTERY_BANDS:
        if mastery < upper:
            return dict(weights), rationale
    return dict(_MASTERY_BANDS[-1][1]), _MASTERY_BANDS[-1][2]


def _shift_weights(
    weights: dict[BloomLevel, float], steps: int
) -> dict[BloomLevel, float]:
    """Move every weight ``steps`` Bloom levels up/down, clamped at the ends."""
    if steps == 0:
        return weights
    shifted: dict[BloomLevel, float] = {}
    for level, w in weights.items():
        idx = BLOOM_ORDER.index(level)
        new_idx = max(0, min(len(BLOOM_ORDER) - 1, idx + steps))
        shifted[BLOOM_ORDER[new_idx]] = shifted.get(BLOOM_ORDER[new_idx], 0.0) + w
    return shifted


def allocate_counts(
    weights: dict[BloomLevel, float], total: int
) -> dict[BloomLevel, int]:
    """Largest-remainder apportionment of ``total`` questions over levels."""
    if total < 1:
        raise ValueError("num_questions must be >= 1")
    raw = {lvl: w * total for lvl, w in weights.items()}
    counts = {lvl: int(v) for lvl, v in raw.items()}  # floor
    remainder = total - sum(counts.values())
    by_fraction = sorted(raw, key=lambda lvl: raw[lvl] - counts[lvl], reverse=True)
    for lvl in by_fraction[:remainder]:
        counts[lvl] += 1
    # A level that received weight but zero questions (small totals) is
    # dropped from the allocation rather than reported as 0.
    return {lvl: c for lvl, c in counts.items() if c > 0}


class AdaptiveQuestionPlanner:
    """Builds a per-student Bloom-targeted MCQ session for one concept."""

    def __init__(
        self,
        mcq_generator: MCQGenerator | None = None,
        bkt: BKTUpdater | None = None,
    ) -> None:
        # Default: the project's own generator (rule-based when no API key).
        self.mcq_gen = mcq_generator or MCQGenerator()
        self.bkt = bkt or BKTUpdater()

    # -- level selection ---------------------------------------------------
    def bloom_weights(
        self, mastery: float, theta: float | None = None
    ) -> dict[BloomLevel, float]:
        """Bloom-level sampling weights for this mastery (theta-adjusted)."""
        if not 0.0 <= mastery <= 1.0:
            raise ValueError(f"mastery must be in [0, 1], got {mastery}")
        weights, _ = _band_for(mastery)
        if theta is not None:
            if theta >= THETA_SHIFT_THRESHOLD:
                weights = _shift_weights(weights, +1)
            elif theta <= -THETA_SHIFT_THRESHOLD:
                weights = _shift_weights(weights, -1)
        return weights

    def recommend_single_level(
        self, mastery: float, theta: float | None = None
    ) -> BloomLevel:
        """The single best next Bloom level (highest-weight level)."""
        weights = self.bloom_weights(mastery, theta)
        # Tie-break toward the higher level: stretch, don't bore.
        return max(weights, key=lambda lvl: (weights[lvl], BLOOM_ORDER.index(lvl)))

    # -- plan construction ---------------------------------------------------
    def plan(
        self,
        state: StudentConceptMastery,
        concept: PKGConcept,
        evidence_spans: Sequence[EvidenceSpan],
        num_questions: int = 5,
        theta: float | None = None,
        diagnosed_misconception_ids: Sequence[str] | None = None,
        seed: int = 42,
    ) -> AdaptiveAssessmentPlan:
        """Plan num_questions for one concept from its evidence spans."""
        if state.concept_id != concept.concept_id:
            raise ValueError(
                f"state concept {state.concept_id!r} != concept {concept.concept_id!r}"
            )
        mastery = float(state.bkt_p_mastery)
        weights, band_rationale = _band_for(mastery)
        rationale = [band_rationale]
        if theta is not None and theta >= THETA_SHIFT_THRESHOLD:
            weights = _shift_weights(weights, +1)
            rationale.append(f"قدرة IRT مرتفعة (θ={theta:.2f}): رفع مستوى Bloom درجة.")
        elif theta is not None and theta <= -THETA_SHIFT_THRESHOLD:
            weights = _shift_weights(weights, -1)
            rationale.append(f"قدرة IRT منخفضة (θ={theta:.2f}): خفض مستوى Bloom درجة.")

        allocation = allocate_counts(weights, num_questions)
        diagnosed = list(
            diagnosed_misconception_ids
            if diagnosed_misconception_ids is not None
            else state.diagnosed_misconceptions
        )

        rng = random.Random(seed)
        questions: list[MCQQuestion] = []
        targeted: list[str] = []
        # Ascending Bloom order: warm up, then stretch.
        for level in BLOOM_ORDER:
            count = allocation.get(level, 0)
            if not count:
                continue
            generated = self.mcq_gen.generate_mcq(
                concept=concept,
                evidence_spans=list(evidence_spans),
                bloom_level=level,
                num_questions=count,
            )
            for q in generated:
                options = list(q.options)
                rng.shuffle(options)  # fix correct-always-first leak
                questions.append(q.model_copy(update={"options": options}))
                for opt in options:
                    if (
                        opt.misconception_id
                        and opt.misconception_id in diagnosed
                        and opt.misconception_id not in targeted
                    ):
                        targeted.append(opt.misconception_id)

        if targeted:
            rationale.append(
                "تستهدف الجلسة مفاهيم خاطئة مشخّصة سابقًا: " + "، ".join(targeted) + "."
            )

        p_correct = self.bkt.predict_correct_probability(state)
        p_after_correct = self.bkt.update_mastery(state, True).bkt_p_mastery
        p_after_wrong = self.bkt.update_mastery(state, False).bkt_p_mastery
        expected_gain = (
            p_correct * p_after_correct + (1.0 - p_correct) * p_after_wrong - mastery
        )

        return AdaptiveAssessmentPlan(
            student_id=state.student_id,
            concept_id=concept.concept_id,
            mastery_before=mastery,
            mastery_class=self.bkt.classify_mastery(mastery),
            irt_theta=theta,
            bloom_allocation={
                lvl.value: allocation[lvl] for lvl in BLOOM_ORDER if lvl in allocation
            },
            questions=questions,
            targeted_misconceptions=targeted,
            predicted_p_correct=round(p_correct, 4),
            expected_mastery_gain=round(expected_gain, 4),
            rationale_ar=rationale,
        )
