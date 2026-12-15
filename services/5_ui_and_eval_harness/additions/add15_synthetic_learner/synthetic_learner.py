"""Synthetic Learner Simulator (mini) for CogitoLearn — add15.

Ground-truth learners with *known* BKT parameters, plus a standard BKT
mastery estimator, run over multiple sessions so estimation quality can be
measured before any real student data exists.

Generative model (classic 4-parameter BKT, Corbett & Anderson):
    latent state per concept: learned (1) / not learned (0)
    P(learned at start)            = p_l0
    P(correct | learned)           = 1 - p_slip
    P(correct | not learned)       = p_guess
    P(not learned -> learned)      = p_transit   (after each opportunity)
    P(learned -> not learned)      = p_forget    (between sessions; 0 = classic BKT)

Estimator: the same posterior + transition update as the project's
``services/4_adaptive_pedagogy/bkt_engine/bkt_updater.py`` (defaults
p_l0=0.15, p_transit=0.15, p_guess=0.20, p_slip=0.10, mastery >= 0.95),
re-implemented here in pure stdlib so this addition runs standalone and
never modifies the original code. The estimator may use the population
defaults while each learner's true parameters differ (parameter mismatch),
or the learner's exact parameters (oracle) for an ablation.

All randomness flows from seeded ``random.Random`` instances: same seed,
same numbers, bit for bit.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field


def _check_prob(name: str, value: float) -> float:
    if not (0.0 <= value <= 1.0):
        raise ValueError(f"{name} must be in [0, 1], got {value}")
    return float(value)


@dataclass(frozen=True)
class BKTParams:
    """Known parameters of one learner (or of the estimator)."""

    p_l0: float = 0.15  # P(already learned before first opportunity)
    p_transit: float = 0.15  # P(learn at each opportunity)
    p_guess: float = 0.20  # P(correct | not learned)
    p_slip: float = 0.10  # P(incorrect | learned)
    p_forget: float = 0.0  # P(forget between sessions); 0 = classic BKT

    def __post_init__(self) -> None:
        for name in ("p_l0", "p_transit", "p_guess", "p_slip", "p_forget"):
            _check_prob(name, getattr(self, name))


# Project defaults, copied from bkt_updater.BKTUpdater / StudentConceptMastery.
PROJECT_DEFAULTS = BKTParams()


@dataclass
class OpportunityRecord:
    """One practice opportunity with ground-truth learned state."""

    learner_id: str
    concept_id: str
    session: int  # 1-based
    opportunity: int  # 1-based, cumulative per learner+concept
    correct: bool
    true_learned_before: bool
    true_learned_after: bool
    est_mastery_before: float  # estimator P(L) before seeing this response
    est_mastery_after: float  # estimator P(L) after update (+transition)


class SyntheticLearner:
    """One virtual student: true latent state + known parameters."""

    def __init__(
        self,
        learner_id: str,
        params: BKTParams,
        concept_ids: Sequence[str],
        rng: random.Random,
    ) -> None:
        self.learner_id = learner_id
        self.params = params
        self.rng = rng
        self.learned: dict[str, bool] = {
            cid: rng.random() < params.p_l0 for cid in concept_ids
        }

    def respond(self, concept_id: str) -> bool:
        """Draw one response from the true state, then apply learning."""
        p_correct = (
            (1.0 - self.params.p_slip)
            if self.learned[concept_id]
            else self.params.p_guess
        )
        correct = self.rng.random() < p_correct
        if not self.learned[concept_id] and self.rng.random() < self.params.p_transit:
            self.learned[concept_id] = True
        return correct

    def end_session(self) -> None:
        """Apply between-session forgetting (no-op when p_forget == 0)."""
        if self.params.p_forget <= 0:
            return
        for cid, state in self.learned.items():
            if state and self.rng.random() < self.params.p_forget:
                self.learned[cid] = False


class BKTEstimator:
    """Standard BKT posterior + transition update, per concept.

    Mirrors bkt_updater.BKTUpdater.update_mastery exactly (including the
    [0.0001, 0.9999] clamp), without depending on pydantic/contracts.
    """

    def __init__(
        self, params: BKTParams = PROJECT_DEFAULTS, mastery_threshold: float = 0.95
    ) -> None:
        self.params = params
        self.mastery_threshold = mastery_threshold
        self.p_mastery: dict[str, float] = {}

    def mastery(self, concept_id: str) -> float:
        """True P(learned) for a concept (prior when untouched)."""
        return self.p_mastery.get(concept_id, self.params.p_l0)

    def predict_correct(self, concept_id: str) -> float:
        """True P(correct) = P(L)(1-slip) + (1-P(L))guess, clamped."""
        p_l = self.mastery(concept_id)
        p = p_l * (1.0 - self.params.p_slip) + (1.0 - p_l) * self.params.p_guess
        return max(0.001, min(0.999, p))

    def update(self, concept_id: str, correct: bool) -> float:
        """Apply one observed answer: Bayes update, then learning transition."""
        p_l, p_s = self.mastery(concept_id), self.params.p_slip
        p_g, p_t = self.params.p_guess, self.params.p_transit
        if correct:
            num = p_l * (1.0 - p_s)
            den = num + (1.0 - p_l) * p_g
        else:
            num = p_l * p_s
            den = num + (1.0 - p_l) * (1.0 - p_g)
        posterior = num / den if den > 0 else p_l
        p_next = posterior + (1.0 - posterior) * p_t
        p_next = max(0.0001, min(0.9999, p_next))
        self.p_mastery[concept_id] = p_next
        return p_next

    def is_mastered(self, concept_id: str) -> bool:
        """True when true P(learned) reaches the mastery threshold."""
        return self.mastery(concept_id) >= self.mastery_threshold


@dataclass
class SimulationConfig:
    """Simulation size and true-parameter sampling ranges."""

    n_learners: int = 200
    concept_ids: list[str] = field(
        default_factory=lambda: ["concept_a", "concept_b", "concept_c"]
    )
    n_sessions: int = 6
    opportunities_per_session: int = 5  # per concept
    seed: int = 42
    # True-parameter heterogeneity: each learner's params are drawn uniformly
    # from these ranges (known/recorded per learner). Set a range to a point
    # (lo == hi) for a homogeneous cohort.
    p_l0_range: tuple = (0.05, 0.30)
    p_transit_range: tuple = (0.05, 0.30)
    p_guess_range: tuple = (0.10, 0.30)
    p_slip_range: tuple = (0.05, 0.20)
    p_forget: float = 0.05  # between sessions; estimator does not model it
    estimator_params: BKTParams = PROJECT_DEFAULTS
    oracle_estimator: bool = False  # estimator sees each learner's true params


@dataclass
class SimulationResult:
    """Records, sampled learner parameters and evaluation metrics."""

    config: dict
    records: list[OpportunityRecord]
    learner_params: dict[str, dict]
    metrics: dict
    per_session: list[dict]


def _draw_params(cfg: SimulationConfig, rng: random.Random) -> BKTParams:
    def sample_uniform(r: tuple) -> float:
        """Sample uniformly from a (low, high) range; fixed when equal."""
        return r[0] if r[0] == r[1] else rng.uniform(r[0], r[1])

    return BKTParams(
        p_l0=sample_uniform(cfg.p_l0_range),
        p_transit=sample_uniform(cfg.p_transit_range),
        p_guess=sample_uniform(cfg.p_guess_range),
        p_slip=sample_uniform(cfg.p_slip_range),
        p_forget=cfg.p_forget,
    )


def _auc(scores: list[float], labels: list[int]) -> float | None:
    """Rank AUC (Mann-Whitney with tie correction); None if one class only."""
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if not n_pos or not n_neg:
        return None
    # Rank-based Mann-Whitney U with average ranks for ties: O(n log n).
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0  # 1-based
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    rank_sum_pos = sum(r for r, y in zip(ranks, labels) if y == 1)
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _metrics(records: list[OpportunityRecord]) -> dict:
    """Estimation quality of est_mastery_after vs true state after."""
    if not records:
        return {}
    errs = [
        r.est_mastery_after - (1.0 if r.true_learned_after else 0.0) for r in records
    ]
    n = len(records)
    return {
        "n_opportunities": n,
        "accuracy_observed": round(sum(r.correct for r in records) / n, 4),
        "true_learned_rate_after": round(
            sum(r.true_learned_after for r in records) / n, 4
        ),
        "mae": round(sum(abs(e) for e in errs) / n, 4),
        "rmse": round(math.sqrt(sum(e * e for e in errs) / n), 4),
        "brier": round(sum(e * e for e in errs) / n, 4),
        "bias_mean_est_minus_true": round(sum(errs) / n, 4),
        "classify_acc_at_0.5": round(
            sum((r.est_mastery_after >= 0.5) == r.true_learned_after for r in records)
            / n,
            4,
        ),
        "auc": (
            round(a, 4)
            if (
                a := _auc(
                    [r.est_mastery_after for r in records],
                    [int(r.true_learned_after) for r in records],
                )
            )
            is not None
            else None
        ),
    }


def simulate(cfg: SimulationConfig) -> SimulationResult:
    """Run a cohort through sessions; estimator tracks every learner."""
    rng = random.Random(cfg.seed)
    records: list[OpportunityRecord] = []
    learner_params: dict[str, dict] = {}
    # First opportunity at which estimate >= 0.95, per learner+concept.
    first_mastered_at: dict[tuple, int] = {}
    final_true: dict[tuple, bool] = {}
    final_est: dict[tuple, float] = {}

    for i in range(cfg.n_learners):
        learner_id = f"synth_{i:04d}"
        params = _draw_params(cfg, rng)
        learner_params[learner_id] = {k: round(v, 4) for k, v in asdict(params).items()}
        learner = SyntheticLearner(learner_id, params, cfg.concept_ids, rng)
        est_params = params if cfg.oracle_estimator else cfg.estimator_params
        estimator = BKTEstimator(est_params)
        opp_counter = {cid: 0 for cid in cfg.concept_ids}

        for session in range(1, cfg.n_sessions + 1):
            for cid in cfg.concept_ids:
                for _ in range(cfg.opportunities_per_session):
                    opp_counter[cid] += 1
                    true_before = learner.learned[cid]
                    est_before = estimator.mastery(cid)
                    correct = learner.respond(cid)
                    est_after = estimator.update(cid, correct)
                    records.append(
                        OpportunityRecord(
                            learner_id=learner_id,
                            concept_id=cid,
                            session=session,
                            opportunity=opp_counter[cid],
                            correct=correct,
                            true_learned_before=true_before,
                            true_learned_after=learner.learned[cid],
                            est_mastery_before=round(est_before, 4),
                            est_mastery_after=round(est_after, 4),
                        )
                    )
                    key = (learner_id, cid)
                    if key not in first_mastered_at and estimator.is_mastered(cid):
                        first_mastered_at[key] = opp_counter[cid]
            if session < cfg.n_sessions:
                learner.end_session()
        for cid in cfg.concept_ids:
            final_true[(learner_id, cid)] = learner.learned[cid]
            final_est[(learner_id, cid)] = estimator.mastery(cid)

    total_pairs = cfg.n_learners * len(cfg.concept_ids)
    mastered_pairs = len(first_mastered_at)
    metrics = _metrics(records)
    metrics.update(
        {
            "learner_concept_pairs": total_pairs,
            "final_true_learned_rate": round(sum(final_true.values()) / total_pairs, 4),
            "final_est_mastered_rate_at_0.95": round(
                sum(v >= 0.95 for v in final_est.values()) / total_pairs, 4
            ),
            "ever_est_mastered_rate": round(mastered_pairs / total_pairs, 4),
            "mean_opportunities_to_est_mastery": (
                round(sum(first_mastered_at.values()) / mastered_pairs, 2)
                if mastered_pairs
                else None
            ),
            # Of pairs the estimator calls mastered at the end, how many truly are.
            "final_mastery_precision": (
                round(
                    sum(1 for k, v in final_est.items() if v >= 0.95 and final_true[k])
                    / max(1, sum(v >= 0.95 for v in final_est.values())),
                    4,
                )
            ),
        }
    )
    per_session = []
    for session in range(1, cfg.n_sessions + 1):
        m = _metrics([r for r in records if r.session == session])
        per_session.append({"session": session, **m})
    cfg_dict = asdict(cfg)
    cfg_dict["estimator_params"] = asdict(cfg.estimator_params)
    return SimulationResult(
        config=cfg_dict,
        records=records,
        learner_params=learner_params,
        metrics=metrics,
        per_session=per_session,
    )
