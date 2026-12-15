"""Tests for add01 Forgetting-Aware BKT x FSRS.

Run:  python -m pytest test_forgetting_bkt.py -v
Expected values are recomputed from the FSRS formulas inline (not
copied from the implementation's outputs).
"""

import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from forgetting_bkt import (
    ForgettingBKTConfig,
    MasteryState,
    days_between,
    decay_state,
    effective_mastery,
    predict_correct_probability,
    retrievability,
)


def make_state(**overrides) -> MasteryState:
    base = {
        "student_id": "stu-1",
        "concept_id": "concept-1",
        "bkt_p_mastery": 0.96,
        "bkt_p_slip": 0.10,
        "bkt_p_guess": 0.20,
        "bkt_p_transit": 0.15,
        "fsrs_stability": 10.0,
        "fsrs_difficulty": 5.0,
        "next_review_due": "2026-12-20T00:00:00+00:00",
        "last_review_at": "2026-12-10T00:00:00+00:00",
    }
    base.update(overrides)
    return MasteryState(**base)


def fsrs5_r(t: float, s: float) -> float:
    return (1.0 + (19.0 / 81.0) * t / s) ** -0.5


# -- retrievability curve ------------------------------------------------
def test_retrievability_matches_fsrs5_formula():
    for t, s in [(1.0, 10.0), (10.0, 10.0), (30.0, 10.0), (90.0, 3.0)]:
        assert retrievability(t, s, "fsrs5") == pytest.approx(fsrs5_r(t, s))
    # At t == S, FSRS-5 retrievability is 0.90 by construction.
    assert retrievability(10.0, 10.0) == pytest.approx(0.90, abs=1e-9)


def test_retrievability_fsrs45_option_matches_project_v1():
    # memory_optimizer.py: R(t, S) = (1 + t / (9 * S)) ** -1
    assert retrievability(18.0, 2.0, "fsrs45") == pytest.approx(
        (1.0 + 18.0 / 18.0) ** -1.0
    )


def test_zero_gap_no_decay():
    state = make_state()
    assert retrievability(0.0, state.fsrs_stability) == 1.0
    assert effective_mastery(state, 0.0) == state.bkt_p_mastery
    decayed, result = decay_state(state, 0.0)
    assert decayed.bkt_p_mastery == state.bkt_p_mastery
    assert result.decay_amount == 0.0


# -- decay behaviour -------------------------------------------------------
def test_decay_formula_and_classification_drop():
    state = make_state()  # p=0.96, S=10, floor=0.15, kappa=1
    decayed, result = decay_state(state, 30.0)
    expected = 0.15 + (0.96 - 0.15) * fsrs5_r(30.0, 10.0)
    assert result.mastery_after == pytest.approx(round(expected, 4))
    assert decayed.bkt_p_mastery == pytest.approx(round(expected, 4))
    assert result.retrievability == pytest.approx(fsrs5_r(30.0, 10.0), abs=1e-6)
    assert result.classification_before == "MASTERED"
    assert result.classification_after == "LEARNING"  # ~0.80 after 30 days
    assert result.decay_amount > 0.0


def test_decay_monotonic_and_bounded_by_floor():
    state = make_state()
    values = [effective_mastery(state, t) for t in (0, 1, 7, 30, 180, 3650)]
    assert values == sorted(values, reverse=True)
    assert all(0.15 <= v <= 0.96 for v in values)
    # Very long gap approaches the floor but never crosses it:
    # R(36500, 10) ~= 0.034, so p_eff ~= 0.15 + 0.81 * 0.034 ~= 0.178.
    long_gap = effective_mastery(state, 36500.0)
    assert 0.15 < long_gap == pytest.approx(0.15 + 0.81 * fsrs5_r(36500.0, 10.0))


def test_higher_stability_decays_less():
    fragile = make_state(fsrs_stability=2.0)
    durable = make_state(fsrs_stability=60.0)
    assert effective_mastery(fragile, 30.0) < effective_mastery(durable, 30.0)


def test_mastery_below_floor_never_rises():
    state = make_state(bkt_p_mastery=0.10)  # below default floor 0.15
    assert effective_mastery(state, 365.0) == 0.10


def test_kappa_zero_disables_and_partial_kappa_softens():
    state = make_state()
    off = ForgettingBKTConfig(kappa=0.0)
    half = ForgettingBKTConfig(kappa=0.5)
    assert effective_mastery(state, 90.0, off) == 0.96
    assert effective_mastery(state, 90.0) < effective_mastery(state, 90.0, half) < 0.96


def test_decay_state_immutable_and_fsrs_fields_untouched():
    state = make_state()
    decayed, _ = decay_state(state, 30.0)
    assert state.bkt_p_mastery == 0.96  # original untouched
    assert decayed.bkt_p_mastery < 0.96
    assert decayed.fsrs_stability == state.fsrs_stability
    assert decayed.fsrs_difficulty == state.fsrs_difficulty
    assert decayed.next_review_due == state.next_review_due
    assert decayed.student_id == state.student_id


def test_predict_correct_drops_after_gap():
    state = make_state()
    fresh = predict_correct_probability(state, 0.0)
    stale = predict_correct_probability(state, 60.0)
    # Emission formula at the frozen mastery (BKTUpdater's version).
    assert fresh == pytest.approx(0.96 * 0.90 + 0.04 * 0.20)
    assert stale < fresh


# -- timestamps / validation ----------------------------------------------
def test_days_between():
    now = datetime(2026, 12, 20, tzinfo=UTC)
    assert days_between("2026-12-10T00:00:00+00:00", now) == pytest.approx(10.0)
    assert days_between("2026-12-10T00:00:00", now) == pytest.approx(
        10.0
    )  # naive = UTC
    assert days_between(None, now) == 0.0
    future = (now + timedelta(days=2)).isoformat()
    assert days_between(future, now) == 0.0  # clock skew clamps, not raises


def test_validation_rejects_bad_inputs():
    with pytest.raises(ValueError):
        make_state(bkt_p_mastery=1.5)
    with pytest.raises(ValueError):
        make_state(fsrs_stability=0.0)
    with pytest.raises(ValueError):
        ForgettingBKTConfig(kappa=1.5)
    state = make_state()
    with pytest.raises(ValueError):
        effective_mastery(state, -1.0)
    with pytest.raises(ValueError):
        retrievability(1.0, 0.0)
    with pytest.raises(ValueError):
        retrievability(1.0, 10.0, "nope")  # type: ignore[arg-type]


def test_dataclass_fallback_path():
    """The no-pydantic fallback must give identical decay numbers."""
    code = (
        "from forgetting_bkt import HAS_PYDANTIC, MasteryState, decay_state\n"
        "assert HAS_PYDANTIC is False\n"
        "s = MasteryState(student_id='a', concept_id='c', bkt_p_mastery=0.96,"
        " fsrs_stability=10.0)\n"
        "d, r = decay_state(s, 30.0)\n"
        "print(d.bkt_p_mastery, r.classification_after)\n"
        "try:\n"
        "    MasteryState(student_id='a', concept_id='c', bkt_p_mastery=2.0)\n"
        "    raise SystemExit('validation missing')\n"
        "except ValueError:\n"
        "    pass\n"
    )
    env = dict(os.environ, COGITOLEARN_FORCE_DATACLASSES="1")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=os.path.dirname(os.path.abspath(__file__)),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,  # returncode asserted explicitly below
    )
    assert proc.returncode == 0, proc.stderr
    # Same value the pydantic path produces for the same inputs.
    expected, _ = decay_state(make_state(), 30.0)
    assert proc.stdout.strip() == f"{expected.bkt_p_mastery} LEARNING"
