"""
IRT CAT next-item selector (2PL) — CogitoLearn addition 12.
============================================================

Selects the next computerised-adaptive-testing (CAT) item: the unused
item carrying the most Fisher information at the student's current
ability estimate, under the two-parameter logistic (2PL) model

    P(correct | theta, a, b) = 1 / (1 + exp(-a * (theta - b)))
    I(theta)                 = a^2 * P * (1 - P)          (max a^2/4 at theta = b)

with ``theta`` = latent ability, ``a`` = discrimination, ``b`` =
difficulty, and scaling constant D = 1 (matching the existing
``irt_engine.irt_model`` in Service 4, whose ``AdaptiveItemSelector``
already does plain maximum-information selection).

What this module adds on top of that baseline
----------------------------------------------
1. **Posterior-expected information.**  Early in a session theta is
   uncertain (large standard error).  Ranking by information at the
   point estimate alone treats theta_hat as exact and gives full
   credit to high-``a`` items whose information peak is very narrow
   (at SE=1 an a=3 item matched to theta keeps only ~46% of its peak
   information in expectation, an a=1 item ~83%).  Here items are
   ranked by
   ``E[I(theta)]`` under ``theta ~ N(theta_hat, SE^2)``, evaluated by
   deterministic quadrature; with ``SE = 0`` it reduces exactly to the
   classic maximum-information rule.
2. **Content balancing** — optional per-concept target proportions
   (test blueprint); only concepts with the largest remaining deficit
   are eligible.
3. **Exposure control** — optional cap on how often an item may be
   administered across sessions, plus optional *randomesque* choice
   among the top-k items (seeded, reproducible).
4. **Enemy items** — pairs that must never appear in the same session
   (e.g. one item giving away another's answer).
5. **Explainable result** — the chosen item with its point/expected
   information, P(correct), approximate SE after administering it, any
   constraint that had to be relaxed, and the full ranked candidate
   list on request.
6. **Stopping rule** helper (target SE / min / max items).

Constraint relaxation order (only when the eligible pool is empty):
concept quota first, then the exposure cap.  Used items and enemy
items are *never* relaxed.  Every relaxation is reported in the
result, never silent.

Standard library only.  Item parameters are assumed already calibrated
(e.g. by ``ItemCalibrator`` in the original engine); this module does
not estimate theta or calibrate items.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "CATSelector",
    "ItemCandidate",
    "RankedItem",
    "SelectionResult",
    "StopDecision",
    "expected_information",
    "fisher_information",
    "prob_correct",
    "select_next_item",
    "should_stop",
]

_EPS = 1e-12


# ----------------------------------------------------------------------
# Item representation
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class ItemCandidate:
    """One calibrated 2PL item in the bank."""

    item_id: str
    concept_id: str
    discrimination: float = 1.0  # a > 0
    difficulty: float = 0.0  # b

    def __post_init__(self) -> None:
        if not str(self.item_id):
            raise ValueError("item_id must be non-empty")
        if not math.isfinite(self.discrimination) or self.discrimination <= 0:
            raise ValueError(
                f"discrimination (a) must be positive and finite, got {self.discrimination!r}"
            )
        if not math.isfinite(self.difficulty):
            raise ValueError(f"difficulty (b) must be finite, got {self.difficulty!r}")

    @classmethod
    def coerce(cls, obj: object) -> ItemCandidate:
        """Accept an ItemCandidate, an IRTItem-like object, or a mapping.

        Mapping keys: ``item_id``/``id``, ``concept_id``/``concept``,
        ``discrimination``/``a``, ``difficulty``/``b``.  This is the
        adapter for the original engine's ``IRTItem`` (same attribute
        names) and for JSON/dict item banks.
        """
        if isinstance(obj, cls):
            return obj
        if isinstance(obj, Mapping):

            def first_present(*keys, default=None):
                """First non-None field among alternative key names."""
                for k in keys:
                    if k in obj and obj[k] is not None:
                        return obj[k]
                return default

            item_id = first_present("item_id", "id")
            if item_id is None:
                raise ValueError(f"mapping item lacks item_id/id: {obj!r}")
            return cls(
                item_id=str(item_id),
                concept_id=str(first_present("concept_id", "concept", default="")),
                discrimination=float(first_present("discrimination", "a", default=1.0)),
                difficulty=float(first_present("difficulty", "b", default=0.0)),
            )
        # Duck-typed object (e.g. irt_engine.irt_model.IRTItem).
        try:
            return cls(
                item_id=str(obj.item_id),  # type: ignore[attr-defined]
                concept_id=str(getattr(obj, "concept_id", "")),
                discrimination=float(obj.discrimination),  # type: ignore[attr-defined]
                difficulty=float(obj.difficulty),  # type: ignore[attr-defined]
            )
        except AttributeError as exc:
            raise TypeError(
                f"cannot coerce {type(obj).__name__} to ItemCandidate: {exc}"
            ) from exc


# ----------------------------------------------------------------------
# 2PL maths
# ----------------------------------------------------------------------
def _check_theta_se(theta: float, se: float = 0.0) -> None:
    if not math.isfinite(theta):
        raise ValueError(f"theta must be finite, got {theta!r}")
    if not math.isfinite(se) or se < 0:
        raise ValueError(f"standard error must be finite and >= 0, got {se!r}")


def prob_correct(theta: float, discrimination: float, difficulty: float) -> float:
    """2PL response probability (numerically stable logistic)."""
    _check_theta_se(theta)
    if not math.isfinite(discrimination) or discrimination <= 0:
        raise ValueError("discrimination (a) must be positive and finite")
    if not math.isfinite(difficulty):
        raise ValueError("difficulty (b) must be finite")
    z = discrimination * (theta - difficulty)
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def fisher_information(theta: float, item: ItemCandidate) -> float:
    """Fisher information of ``item`` at ``theta``: a^2 * P * Q."""
    p = prob_correct(theta, item.discrimination, item.difficulty)
    return item.discrimination**2 * p * (1.0 - p)


def expected_information(
    theta: float, se: float, item: ItemCandidate, n_points: int = 41
) -> float:
    """E[I(theta)] for theta ~ N(theta_hat, se^2), by trapezoid quadrature.

    Integrates over theta_hat +/- 4*SE with normal-density weights
    (renormalised, so truncation at 4 sigma is accounted for).
    ``se == 0`` returns the point information exactly.
    """
    _check_theta_se(theta, se)
    if se == 0.0:
        return fisher_information(theta, item)
    if n_points < 3 or n_points % 2 == 0:
        raise ValueError("n_points must be an odd integer >= 3")
    lo, hi = theta - 4.0 * se, theta + 4.0 * se
    step = (hi - lo) / (n_points - 1)
    weighted = 0.0
    weight_sum = 0.0
    for i in range(n_points):
        t = lo + i * step
        w = math.exp(-0.5 * ((t - theta) / se) ** 2)
        if i in (0, n_points - 1):
            w *= 0.5  # trapezoid ends
        weighted += w * fisher_information(t, item)
        weight_sum += w
    return weighted / weight_sum


# ----------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class RankedItem:
    """Candidate item scored at the current theta estimate."""

    item: ItemCandidate
    information: float  # point Fisher information at theta_hat
    expected_information: float  # E[I] under N(theta_hat, SE^2) — ranking score
    p_correct: float  # P(correct | theta_hat)


@dataclass(frozen=True)
class SelectionResult:
    """The chosen item with its information and any relaxations used."""

    item: ItemCandidate
    information: float
    expected_information: float
    p_correct: float
    theta: float
    se: float
    #: Approximate posterior SE after this item: 1/sqrt(1/SE^2 + I).
    #: None when SE == 0 (no prior uncertainty to update).
    expected_se_after: float | None
    n_candidates: int  # eligible pool size the choice came from
    relaxations: tuple = ()  # e.g. ("concept_quota", "exposure_cap")
    explanation: str = ""


@dataclass(frozen=True)
class StopDecision:
    """Whether to stop the adaptive test, and why."""

    stop: bool
    reason: str


# ----------------------------------------------------------------------
# Selector
# ----------------------------------------------------------------------
class CATSelector:
    """Maximum-(expected-)information next-item selection with constraints.

    Parameters
    ----------
    concept_targets:
        Optional blueprint weights per concept, e.g.
        ``{"algebra": 0.6, "geometry": 0.4}`` (normalised internally).
        Concepts absent from the mapping get target 0 while any listed
        concept still has a deficit.
    max_exposure_rate:
        Optional cap in (0, 1]: an item administered in at least this
        fraction of past sessions is ineligible (needs
        ``exposure_counts`` + ``total_sessions`` at select time).
    enemy_pairs:
        Iterable of 2-tuples of item_ids that must not co-occur.
    top_k:
        Randomesque exposure control: choose uniformly among the
        top-``top_k`` ranked items.  ``top_k=1`` (default) is the pure
        maximum-information rule.
    seed:
        Seed for the randomesque RNG (reproducible sessions/tests).
    """

    def __init__(
        self,
        concept_targets: Mapping[str, float] | None = None,
        max_exposure_rate: float | None = None,
        enemy_pairs: Iterable[Sequence[str]] = (),
        top_k: int = 1,
        seed: int | None = None,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if max_exposure_rate is not None and not (0.0 < max_exposure_rate <= 1.0):
            raise ValueError("max_exposure_rate must be in (0, 1]")
        self.top_k = top_k
        self.max_exposure_rate = max_exposure_rate
        self._rng = random.Random(seed)

        self.concept_targets: dict | None = None
        if concept_targets is not None:
            if any((not math.isfinite(v)) or v < 0 for v in concept_targets.values()):
                raise ValueError("concept target weights must be finite and >= 0")
            total = sum(concept_targets.values())
            if total <= 0:
                raise ValueError("concept target weights must sum to > 0")
            self.concept_targets = {k: v / total for k, v in concept_targets.items()}

        self._enemies: dict = {}
        for pair in enemy_pairs:
            pair = tuple(pair)
            if len(pair) != 2 or pair[0] == pair[1]:
                raise ValueError(f"enemy pair must be two distinct item_ids: {pair!r}")
            a, b = str(pair[0]), str(pair[1])
            self._enemies.setdefault(a, set()).add(b)
            self._enemies.setdefault(b, set()).add(a)

    # -- pool construction ---------------------------------------------
    def _eligible(
        self,
        bank: Sequence[ItemCandidate],
        used: set,
        concept_counts: Mapping[str, int],
        exposure_counts: Mapping[str, int],
        total_sessions: int,
        apply_quota: bool,
        apply_exposure: bool,
    ) -> list:
        # Never relaxed: already used, or enemy of a used item.
        banned = set(used)
        for uid in used:
            banned |= self._enemies.get(uid, set())
        pool = [it for it in bank if it.item_id not in banned]

        if apply_exposure and self.max_exposure_rate is not None and total_sessions > 0:
            cap = self.max_exposure_rate
            pool = [
                it
                for it in pool
                if exposure_counts.get(it.item_id, 0) / total_sessions < cap
            ]

        if apply_quota and self.concept_targets is not None and pool:
            administered = sum(concept_counts.values())
            # Deficit if this item were next: target share of the
            # (administered + 1) items so far incl. the new one.
            # Deficits over ALL blueprint concepts, not just those in
            # the pool: if the most-deficient concept has no items left,
            # the strict pool is empty and select() relaxes the quota
            # (and reports it) instead of silently breaking blueprint.
            concepts = set(self.concept_targets) | {it.concept_id for it in pool}
            deficits = {
                c: self.concept_targets.get(c, 0.0) * (administered + 1)
                - concept_counts.get(c, 0)
                for c in concepts
            }
            best = max(deficits.values())
            if best > _EPS:
                pool = [it for it in pool if deficits[it.concept_id] >= best - _EPS]
            # else: every concept is at/over target — quota imposes nothing.
        return pool

    def _rank_pool(
        self, theta: float, se: float, pool: Sequence[ItemCandidate]
    ) -> list:
        ranked = [
            RankedItem(
                item=it,
                information=fisher_information(theta, it),
                expected_information=expected_information(theta, se, it),
                p_correct=prob_correct(theta, it.discrimination, it.difficulty),
            )
            for it in pool
        ]
        # Deterministic: score, then point info, then |b - theta|, then id.
        ranked.sort(
            key=lambda r: (
                -r.expected_information,
                -r.information,
                abs(r.item.difficulty - theta),
                r.item.item_id,
            )
        )
        return ranked

    # -- public API ------------------------------------------------------
    def rank(
        self,
        theta: float,
        bank: Iterable[object],
        se: float = 0.0,
        used_item_ids: Iterable[str] = (),
        concept_counts: Mapping[str, int] | None = None,
        exposure_counts: Mapping[str, int] | None = None,
        total_sessions: int = 0,
    ) -> list:
        """All eligible items, best first (constraints applied, no relaxation)."""
        _check_theta_se(theta, se)
        items = self._validated_bank(bank)
        pool = self._eligible(
            items,
            set(map(str, used_item_ids)),
            concept_counts or {},
            exposure_counts or {},
            total_sessions,
            apply_quota=True,
            apply_exposure=True,
        )
        return self._rank_pool(theta, se, pool)

    def select(
        self,
        theta: float,
        bank: Iterable[object],
        se: float = 0.0,
        used_item_ids: Iterable[str] = (),
        concept_counts: Mapping[str, int] | None = None,
        exposure_counts: Mapping[str, int] | None = None,
        total_sessions: int = 0,
    ) -> SelectionResult | None:
        """Choose the next item, or None if the bank is exhausted.

        ``concept_counts`` = items already administered per concept in
        this session (defaults to counting ``used_item_ids`` found in
        the bank).  Relaxation order when the pool is empty: concept
        quota, then exposure cap; used/enemy are never relaxed.
        """
        _check_theta_se(theta, se)
        items = self._validated_bank(bank)
        used = set(map(str, used_item_ids))
        if concept_counts is None:
            concept_counts = {}
            for it in items:
                if it.item_id in used:
                    concept_counts[it.concept_id] = (
                        concept_counts.get(it.concept_id, 0) + 1
                    )
        exposure_counts = exposure_counts or {}

        attempts = [
            (True, True, ()),
            (False, True, ("concept_quota",)),
            (False, False, ("concept_quota", "exposure_cap")),
        ]
        pool: list = []
        relaxations: tuple = ()
        for apply_quota, apply_exposure, relaxed in attempts:
            pool = self._eligible(
                items,
                used,
                concept_counts,
                exposure_counts,
                total_sessions,
                apply_quota,
                apply_exposure,
            )
            if pool:
                relaxations = relaxed
                break
        if not pool:
            return None
        # Report only relaxations that were actually in force.
        relaxations = tuple(
            r
            for r in relaxations
            if (r == "concept_quota" and self.concept_targets is not None)
            or (r == "exposure_cap" and self.max_exposure_rate is not None)
        )

        ranked = self._rank_pool(theta, se, pool)
        k = min(self.top_k, len(ranked))
        chosen = ranked[0] if k == 1 else ranked[self._rng.randrange(k)]

        expected_se_after = None
        if se > 0:
            expected_se_after = 1.0 / math.sqrt(1.0 / se**2 + chosen.information)

        explanation = (
            f"theta={theta:.3f} SE={se:.3f}: item {chosen.item.item_id} "
            f"(concept={chosen.item.concept_id}, a={chosen.item.discrimination:.3f}, "
            f"b={chosen.item.difficulty:.3f}) has expected information "
            f"{chosen.expected_information:.4f} (point {chosen.information:.4f}), "
            f"P(correct)={chosen.p_correct:.3f}, chosen from {len(pool)} eligible"
            + (f" via randomesque top-{k}" if k > 1 else " as maximum information")
            + (f"; relaxed: {', '.join(relaxations)}" if relaxations else "")
            + "."
        )
        return SelectionResult(
            item=chosen.item,
            information=chosen.information,
            expected_information=chosen.expected_information,
            p_correct=chosen.p_correct,
            theta=theta,
            se=se,
            expected_se_after=expected_se_after,
            n_candidates=len(pool),
            relaxations=relaxations,
            explanation=explanation,
        )

    @staticmethod
    def _validated_bank(bank: Iterable[object]) -> list:
        items = [ItemCandidate.coerce(obj) for obj in bank]
        seen: set = set()
        for it in items:
            if it.item_id in seen:
                raise ValueError(f"duplicate item_id in bank: {it.item_id!r}")
            seen.add(it.item_id)
        return items


def select_next_item(
    theta: float,
    bank: Iterable[object],
    se: float = 0.0,
    used_item_ids: Iterable[str] = (),
    **selector_kwargs,
) -> SelectionResult | None:
    """One-shot convenience wrapper around :class:`CATSelector`."""
    return CATSelector(**selector_kwargs).select(
        theta, bank, se=se, used_item_ids=used_item_ids
    )


def should_stop(
    se: float,
    n_administered: int,
    target_se: float = 0.30,
    min_items: int = 5,
    max_items: int = 20,
) -> StopDecision:
    """CAT stopping rule: precision reached, or item budget exhausted.

    The SE target is only honoured after ``min_items`` (a lucky early
    streak can make SE look small before theta is trustworthy);
    ``max_items`` always stops.
    """
    _check_theta_se(0.0, se)
    if target_se <= 0 or min_items < 0 or max_items < 1 or min_items > max_items:
        raise ValueError(
            "require target_se > 0 and 0 <= min_items <= max_items, max_items >= 1"
        )
    if n_administered >= max_items:
        return StopDecision(True, f"max_items reached ({n_administered}/{max_items})")
    if n_administered >= min_items and se <= target_se:
        return StopDecision(
            True,
            f"target SE reached (SE={se:.3f} <= {target_se:.3f} after {n_administered} items)",
        )
    return StopDecision(
        False,
        f"continue (SE={se:.3f}, target {target_se:.3f}, items {n_administered}/{max_items})",
    )
