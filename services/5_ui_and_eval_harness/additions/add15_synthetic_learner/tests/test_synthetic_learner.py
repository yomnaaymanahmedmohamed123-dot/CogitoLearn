"""Tests for add15 synthetic learner + BKT estimator (stdlib + pytest only)."""

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from synthetic_learner import (
    PROJECT_DEFAULTS,
    BKTEstimator,
    BKTParams,
    SimulationConfig,
    SyntheticLearner,
    simulate,
)


def test_params_validation():
    with pytest.raises(ValueError):
        BKTParams(p_guess=1.5)
    with pytest.raises(ValueError):
        BKTParams(p_slip=-0.1)


def test_estimator_matches_hand_computed_bkt():
    # Project defaults: p_l0=.15 p_t=.15 p_g=.20 p_s=.10.
    # Correct: posterior = .15*.9 / (.15*.9 + .85*.2) = .135/.305 = .4426...
    # after transition: .4426 + (1-.4426)*.15 = .5262...
    est = BKTEstimator()
    assert est.mastery("c") == pytest.approx(0.15)
    assert est.update("c", True) == pytest.approx(0.526229, abs=1e-5)
    # Incorrect from prior: posterior = .15*.1/(.15*.1+.85*.8)=.015/.695=.02158
    # after transition: .02158 + .97842*.15 = .16835
    est2 = BKTEstimator()
    assert est2.update("c", False) == pytest.approx(0.168345, abs=1e-5)


def test_estimator_monotonic_and_bounded():
    est = BKTEstimator()
    vals = [est.update("c", True) for _ in range(30)]
    assert vals == sorted(vals)
    assert 0.95 <= vals[-1] <= 0.9999
    assert est.is_mastered("c")
    est_wrong = BKTEstimator()
    for _ in range(30):
        v = est_wrong.update("c", False)
    assert 0.0001 <= v < 0.5


def test_predict_correct_formula():
    est = BKTEstimator()
    # .15*.9 + .85*.2 = .305
    assert est.predict_correct("c") == pytest.approx(0.305)


def test_learner_deterministic_transition_and_guess():
    # p_transit=1: an unlearned learner is learned after one opportunity.
    learner = SyntheticLearner(
        "s",
        BKTParams(p_l0=0.0, p_transit=1.0, p_guess=0.0, p_slip=0.0),
        ["c"],
        random.Random(0),
    )
    assert learner.learned["c"] is False
    assert learner.respond("c") is False  # p_guess=0
    assert learner.learned["c"] is True
    assert learner.respond("c") is True  # p_slip=0


def test_forgetting_between_sessions():
    learner = SyntheticLearner(
        "s", BKTParams(p_l0=1.0, p_forget=1.0), ["c"], random.Random(0)
    )
    assert learner.learned["c"] is True
    learner.end_session()
    assert learner.learned["c"] is False
    # Classic BKT: p_forget=0 never forgets.
    learner2 = SyntheticLearner("s", BKTParams(p_l0=1.0), ["c"], random.Random(0))
    learner2.end_session()
    assert learner2.learned["c"] is True


def test_simulate_reproducible_same_seed():
    cfg = SimulationConfig(n_learners=20, n_sessions=3)
    a, b = simulate(cfg), simulate(cfg)
    assert a.metrics == b.metrics
    assert [(r.correct, r.est_mastery_after) for r in a.records] == [
        (r.correct, r.est_mastery_after) for r in b.records
    ]
    c = simulate(SimulationConfig(n_learners=20, n_sessions=3, seed=7))
    assert c.metrics != a.metrics


def test_simulate_shape_and_known_params_recorded():
    cfg = SimulationConfig(n_learners=10, n_sessions=4, opportunities_per_session=3)
    res = simulate(cfg)
    assert len(res.records) == 10 * 3 * 4 * 3  # learners*concepts*sess*opp
    assert len(res.per_session) == 4
    assert len(res.learner_params) == 10
    for p in res.learner_params.values():
        assert 0.05 <= p["p_l0"] <= 0.30
        assert 0.05 <= p["p_transit"] <= 0.30
        assert p["p_forget"] == cfg.p_forget
    assert res.metrics["learner_concept_pairs"] == 30
    assert 0.0 <= res.metrics["mae"] <= 1.0
    assert res.metrics["auc"] is None or 0.5 <= res.metrics["auc"] <= 1.0


def test_learning_raises_true_mastery_over_sessions():
    # No forgetting + decent transit: true learned rate must climb.
    cfg = SimulationConfig(
        n_learners=100, n_sessions=6, p_forget=0.0, p_transit_range=(0.15, 0.15)
    )
    res = simulate(cfg)
    first = res.per_session[0]["true_learned_rate_after"]
    last = res.per_session[-1]["true_learned_rate_after"]
    assert last > first + 0.2
    assert res.metrics["final_true_learned_rate"] > 0.8


def test_oracle_estimator_not_worse_than_mismatched():
    # Same seed/cohort; oracle (true params, incl. no-forget mismatch only
    # via p_forget which estimator ignores) should track at least as well.
    base = SimulationConfig(n_learners=100, n_sessions=6, p_forget=0.0)
    mismatched = simulate(base)
    oracle = simulate(
        SimulationConfig(
            n_learners=100, n_sessions=6, p_forget=0.0, oracle_estimator=True
        )
    )
    assert oracle.metrics["mae"] <= mismatched.metrics["mae"] + 0.02


def test_project_defaults_match_original_bkt():
    # simulator_impl bkt_updater defaults / StudentConceptMastery defaults.
    assert PROJECT_DEFAULTS == BKTParams(
        p_l0=0.15, p_transit=0.15, p_guess=0.20, p_slip=0.10, p_forget=0.0
    )
