"""Tests for add04 confidence calibration.

All expected values below are hand-computed from the definitions in
confidence_calibration.py (synthetic records only — no empirical claims).
Run:  python -m pytest test_confidence_calibration.py -q
"""

import math

import pytest
from confidence_calibration import (
    DEFAULT_P_GUESS,
    DEFAULT_P_SLIP,
    ConfidenceRecord,
    brier_score,
    calibration_report,
    expected_calibration_error,
    maximum_calibration_error,
    normalize_confidence,
    personalize_slip_guess,
    recalibrate,
    reliability_bins,
)


def rec(conf, correct, mastery=None):
    return ConfidenceRecord(confidence=conf, correct=correct, p_mastery=mastery)


# --------------------------------------------------------------------------- #
# Input validation / normalisation
# --------------------------------------------------------------------------- #
def test_record_rejects_out_of_range_confidence():
    with pytest.raises(ValueError):
        rec(1.2, True)
    with pytest.raises(ValueError):
        rec(-0.1, False)
    with pytest.raises(ValueError):
        rec(float("nan"), True)
    with pytest.raises(ValueError):
        rec(0.5, True, mastery=1.5)


def test_normalize_confidence_scales():
    assert normalize_confidence(0.75) == 0.75
    assert normalize_confidence(75, "percent") == 0.75
    assert normalize_confidence(0, "percent") == 0.0
    assert normalize_confidence(1, "likert5") == 0.1
    assert normalize_confidence(3, "likert5") == 0.5
    assert normalize_confidence(5, "likert5") == 0.9
    with pytest.raises(ValueError):
        normalize_confidence(101, "percent")
    with pytest.raises(ValueError):
        normalize_confidence(0, "likert5")
    with pytest.raises(ValueError):
        normalize_confidence(0.5, "stars")


def test_empty_records_rejected_everywhere():
    for fn in (
        brier_score,
        expected_calibration_error,
        calibration_report,
        personalize_slip_guess,
    ):
        with pytest.raises(ValueError):
            fn([])


# --------------------------------------------------------------------------- #
# Brier score (hand-computed)
# --------------------------------------------------------------------------- #
def test_brier_perfect_and_worst():
    assert brier_score([(1.0, True), (0.0, False)]) == 0.0
    assert brier_score([(1.0, False), (0.0, True)]) == 1.0


def test_brier_hand_computed():
    # (0.9-1)^2 = 0.01 ; (0.9-0)^2 = 0.81 ; mean = 0.41
    assert brier_score([(0.9, True), (0.9, False)]) == pytest.approx(0.41)
    # always saying 0.5 gives 0.25 whatever happens
    assert brier_score([(0.5, True), (0.5, False)]) == pytest.approx(0.25)


def test_brier_accepts_records_and_pairs_equivalently():
    pairs = [(0.8, True), (0.3, False), (0.6, True)]
    records = [rec(c, ok) for c, ok in pairs]
    assert brier_score(pairs) == brier_score(records)


# --------------------------------------------------------------------------- #
# ECE / MCE / reliability bins (hand-computed)
# --------------------------------------------------------------------------- #
def test_ece_perfectly_calibrated_bin_is_zero():
    # ten statements at 0.5, exactly half correct -> gap 0
    records = [rec(0.5, i < 5) for i in range(10)]
    assert expected_calibration_error(records) == pytest.approx(0.0)
    assert maximum_calibration_error(records) == pytest.approx(0.0)


def test_ece_overconfident_hand_computed():
    # ten statements at 0.9, half correct -> |0.5 - 0.9| = 0.4, weight 1
    records = [rec(0.9, i < 5) for i in range(10)]
    assert expected_calibration_error(records) == pytest.approx(0.4)
    assert maximum_calibration_error(records) == pytest.approx(0.4)


def test_ece_two_bins_weighted():
    # bin [0.1,0.2): conf 0.1, acc 0   -> gap 0.1, weight 1/2
    # bin [0.9,1.0]: conf 0.9, acc 1   -> gap 0.1, weight 1/2  => ECE 0.1
    records = [rec(0.1, False), rec(0.1, False), rec(0.9, True), rec(0.9, True)]
    assert expected_calibration_error(records) == pytest.approx(0.1)


def test_reliability_bins_shape_and_edges():
    bins = reliability_bins(
        [rec(0.0, False), rec(1.0, True), rec(0.95, True)], n_bins=10
    )
    assert len(bins) == 10
    assert bins[0].count == 1 and bins[0].accuracy == 0.0
    # confidence exactly 1.0 lands in the LAST bin, not out of range
    assert bins[-1].count == 2
    assert bins[-1].mean_confidence == pytest.approx(0.975)
    assert bins[-1].accuracy == 1.0
    # empty bins are reported, not hidden
    assert bins[5].count == 0
    assert bins[5].mean_confidence is None and bins[5].gap is None
    with pytest.raises(ValueError):
        reliability_bins([rec(0.5, True)], n_bins=0)


def test_ece_depends_on_bin_count_documented_behaviour():
    # Same data, coarser bins can hide miscalibration: 1 bin averages out.
    records = [rec(0.1, True)] * 5 + [rec(0.9, False)] * 5
    assert expected_calibration_error(records, n_bins=10) == pytest.approx(0.9)
    assert expected_calibration_error(records, n_bins=1) == pytest.approx(0.0)


# --------------------------------------------------------------------------- #
# Calibration report / quadrants
# --------------------------------------------------------------------------- #
def test_report_fields_and_quadrants():
    records = [
        rec(0.9, True),  # confident correct
        rec(0.8, False),  # confident wrong
        rec(0.7, True),  # threshold is inclusive -> confident correct
        rec(0.4, True),  # unconfident correct
        rec(0.2, False),  # unconfident wrong
    ]
    rep = calibration_report(records)
    assert rep.n == 5
    assert rep.accuracy == pytest.approx(0.6)
    assert rep.mean_confidence == pytest.approx(0.6)
    assert rep.overconfidence_gap == pytest.approx(0.0)
    assert (
        rep.confident_correct,
        rep.confident_wrong,
        rep.unconfident_correct,
        rep.unconfident_wrong,
    ) == (2, 1, 1, 1)
    d = rep.as_dict()
    assert d["quadrants"]["confident_wrong"] == 1
    assert len(d["bins"]) == 10
    assert 0.0 <= d["brier"] <= 1.0 and 0.0 <= d["ece"] <= 1.0


def test_report_overconfidence_sign():
    over = calibration_report([rec(0.95, i < 2) for i in range(10)])
    assert over.overconfidence_gap > 0
    under = calibration_report([rec(0.2, i < 9) for i in range(10)])
    assert under.overconfidence_gap < 0


# --------------------------------------------------------------------------- #
# Personalised p_slip / p_guess
# --------------------------------------------------------------------------- #
def test_personalize_below_min_records_keeps_defaults():
    records = [rec(0.95, False, mastery=0.95)] * 5
    out = personalize_slip_guess(records, min_records=10)
    assert out.applied is False
    assert out.p_slip == DEFAULT_P_SLIP
    assert out.p_guess == DEFAULT_P_GUESS
    assert out.as_state_update() == {"bkt_p_slip": 0.10, "bkt_p_guess": 0.20}


def test_confident_wrong_at_high_mastery_raises_p_slip():
    # Knew it (m=0.9), was sure (c=0.9), still missed: classic slip pattern.
    records = [rec(0.9, False, mastery=0.9)] * 30
    out = personalize_slip_guess(records)
    assert out.applied is True
    assert out.p_slip > DEFAULT_P_SLIP
    # No low-mastery mass, so p_guess stays at (shrunk to) its default.
    assert out.p_guess == pytest.approx(DEFAULT_P_GUESS, abs=0.05)


def test_unconfident_correct_at_low_mastery_raises_p_guess():
    # Didn't know it (m=0.1), unsure (c=0.2), got it right: guess pattern.
    records = [rec(0.2, True, mastery=0.1)] * 30
    out = personalize_slip_guess(records)
    assert out.p_guess > DEFAULT_P_GUESS
    assert out.p_slip == pytest.approx(DEFAULT_P_SLIP, abs=0.05)


def test_well_calibrated_student_stays_near_defaults():
    # High mastery + confident + correct, low mastery + unsure + wrong:
    # neither slip nor guess evidence accumulates.
    records = [rec(0.9, True, mastery=0.9)] * 15 + [rec(0.2, False, mastery=0.1)] * 15
    out = personalize_slip_guess(records)
    assert out.p_slip <= DEFAULT_P_SLIP
    assert out.p_guess <= DEFAULT_P_GUESS


def test_stronger_prior_shrinks_harder_toward_default():
    records = [rec(0.9, False, mastery=0.9)] * 30
    weak = personalize_slip_guess(records, prior_strength=2.0)
    strong = personalize_slip_guess(records, prior_strength=200.0)
    assert DEFAULT_P_SLIP < strong.p_slip < weak.p_slip


def test_more_evidence_moves_estimate_further():
    few = personalize_slip_guess([rec(0.9, False, mastery=0.9)] * 10)
    many = personalize_slip_guess([rec(0.9, False, mastery=0.9)] * 100)
    assert few.p_slip < many.p_slip


def test_estimates_are_clipped_and_identifiable():
    # Extreme slip evidence must clip at the bound, never approach 1.
    out = personalize_slip_guess(
        [rec(1.0, False, mastery=1.0)] * 500, prior_strength=1.0
    )
    assert out.p_slip == pytest.approx(0.40)
    assert out.p_slip + out.p_guess < 1.0
    out2 = personalize_slip_guess(
        [rec(0.0, True, mastery=0.0)] * 500, prior_strength=1.0
    )
    assert out2.p_guess == pytest.approx(0.45)
    assert out2.p_slip + out2.p_guess < 1.0


def test_personalize_rejects_bad_configuration():
    records = [rec(0.5, True)] * 10
    with pytest.raises(ValueError):
        personalize_slip_guess(records, prior_strength=0)
    with pytest.raises(ValueError):
        personalize_slip_guess(records, slip_bounds=(0.5, 0.4))
    with pytest.raises(ValueError):  # bounds would allow slip+guess >= 1
        personalize_slip_guess(
            records, slip_bounds=(0.01, 0.6), guess_bounds=(0.01, 0.5)
        )


def test_personalize_without_mastery_uses_neutral_half():
    # No p_mastery supplied: still runs, evidence is symmetric-weighted.
    out = personalize_slip_guess([rec(0.9, False)] * 20)
    assert out.applied is True
    assert out.slip_opportunity == pytest.approx(10.0)  # 20 * 0.5
    assert out.guess_opportunity == pytest.approx(10.0)
    assert out.p_slip > DEFAULT_P_SLIP


# --------------------------------------------------------------------------- #
# Recalibration lookup
# --------------------------------------------------------------------------- #
def test_recalibrate_shrinks_toward_observed_accuracy():
    # Says 0.9, right half the time (10 records): with prior_strength=5,
    # (5*0.9 + 5) / (5 + 10) = 9.5/15 = 0.6333...
    records = [rec(0.9, i < 5) for i in range(10)]
    assert recalibrate(0.9, records, prior_strength=5.0) == pytest.approx(9.5 / 15)
    # No shrinkage -> raw observed accuracy of the bin.
    assert recalibrate(0.9, records, prior_strength=0.0) == pytest.approx(0.5)


def test_recalibrate_empty_bin_returns_stated_confidence():
    records = [rec(0.9, True)] * 10
    assert recalibrate(0.3, records) == 0.3
    with pytest.raises(ValueError):
        recalibrate(1.5, records)


def test_all_outputs_stay_in_probability_range():
    records = [rec(c / 10, c % 3 == 0, mastery=c / 10) for c in range(11)] * 4
    rep = calibration_report(records)
    for value in (rep.brier, rep.ece, rep.mce, rep.accuracy, rep.mean_confidence):
        assert 0.0 <= value <= 1.0 and not math.isnan(value)
    out = personalize_slip_guess(records)
    assert 0.0 < out.p_slip < 1.0 and 0.0 < out.p_guess < 1.0
