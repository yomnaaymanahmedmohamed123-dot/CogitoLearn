"""Tests for add11 classical item analysis (hand-checked values)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest
from item_analysis import (
    ItemAnalysisConfig,
    analyze_choices,
    analyze_responses,
    seed_irt_parameters,
)


def graded_class(n=40):
    """Student i (0=weakest) masters items at rising thresholds."""
    thresholds = [8, 16, 24, 32]  # p = .80, .60, .40, .20
    return [[1 if i >= t else 0 for t in thresholds] for i in range(n)]


# --- difficulty -----------------------------------------------------------


def test_difficulty_is_proportion_correct():
    result = analyze_responses(graded_class(), item_ids=["a", "b", "c", "d"])
    assert [it.difficulty for it in result.items] == pytest.approx(
        [0.80, 0.60, 0.40, 0.20]
    )
    assert result.items[1].difficulty_label == "ideal"
    assert result.items[3].difficulty_label == "hard"
    assert "TOO_HARD" in result.items[3].flags


def test_partial_credit_difficulty_normalised_by_max():
    scores = [[4, 1], [2, 1], [0, 0], [4, 0]] * 5
    result = analyze_responses(scores, max_scores=[4, 1])
    assert result.items[0].difficulty == pytest.approx(0.625)  # mean 2.5/4
    assert result.kr20 is None  # not dichotomous
    assert result.cronbach_alpha is not None


# --- discrimination -------------------------------------------------------


def test_good_items_discriminate_positively():
    result = analyze_responses(graded_class())
    for it in result.items:
        assert it.corrected_point_biserial > 0.30
        assert it.upper_lower_d > 0.20


def test_upper_lower_d_exact():
    # Totals rank students 0..2 top (A=1) and 6,7,9 bottom (A=0); k=3.
    a = [1, 1, 1, 0, 0, 0, 0, 0, 1, 0]
    bc = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    scores = [[a[i], bc[i], bc[i]] for i in range(10)]
    item = analyze_responses(scores).items[0]
    assert item.difficulty == pytest.approx(0.4)  # 4 of 10 correct
    assert item.upper_lower_d == pytest.approx(1.0)


def test_negative_discrimination_is_discarded():
    # Strong students (items b,c right) miss item a; weak students get it.
    scores = [[0, 1, 1]] * 10 + [[1, 0, 0]] * 10
    item = analyze_responses(scores).items[0]
    assert item.corrected_point_biserial < 0
    assert "NEGATIVE_DISCRIMINATION" in item.flags
    assert item.verdict == "DISCARD"


def test_no_variance_item_flagged():
    scores = [[1, i % 2, (i // 2) % 2] for i in range(20)]
    item = analyze_responses(scores).items[0]
    assert item.difficulty == 1.0
    assert "NO_VARIANCE" in item.flags and "VERY_EASY" in item.flags
    assert item.corrected_point_biserial == 0.0


# --- reliability ----------------------------------------------------------


def test_alpha_perfect_and_independent():
    perfect = analyze_responses([[1, 1]] * 10 + [[0, 0]] * 10)
    assert perfect.cronbach_alpha == pytest.approx(1.0)
    assert perfect.kr20 == pytest.approx(1.0)
    assert perfect.sem == pytest.approx(0.0)

    independent = analyze_responses([[1, 1], [1, 0], [0, 1], [0, 0]] * 5)
    assert independent.cronbach_alpha == pytest.approx(0.0)
    assert independent.kr20 == pytest.approx(0.0)


def test_kr20_equals_alpha_for_dichotomous():
    result = analyze_responses(graded_class())
    assert result.kr20 == pytest.approx(result.cronbach_alpha)
    assert 0.0 < result.cronbach_alpha <= 1.0
    assert result.sem == pytest.approx(
        result.sd_total * (1 - result.cronbach_alpha) ** 0.5, abs=1e-3
    )


def test_alpha_if_deleted_exposes_bad_item():
    good = graded_class()
    scores = [row + [1 - row[1]] for row in good]  # reversed noise item
    result = analyze_responses(scores)
    bad = result.items[-1]
    assert bad.alpha_if_deleted > result.cronbach_alpha
    assert "ALPHA_IMPROVES_WITHOUT_ITEM" in bad.flags


def test_single_item_has_no_alpha():
    result = analyze_responses([[1], [0]] * 10)
    assert result.cronbach_alpha is None and result.sem is None
    assert result.warnings


# --- choices / distractors ------------------------------------------------


def mcq_class():
    """20 strong pick key A on q1; 20 weak split B/C; D never chosen."""
    choices, key = [], ["A", "A", "A"]
    for i in range(40):
        strong = i >= 20
        q1 = "A" if strong else ("B" if i % 2 else "C")
        rest = "A" if i >= 10 else "B"
        choices.append([q1, rest, rest])
    return choices, key


def test_distractor_rates_and_dead_option():
    choices, key = mcq_class()
    result = analyze_choices(choices, key, option_ids=[["A", "B", "C", "D"]] * 3)
    q1 = result.items[0]
    rates = {o.option_id: o.rate for o in q1.options}
    assert rates == {"A": 0.5, "B": 0.25, "C": 0.25, "D": 0.0}
    assert sum(rates.values()) == pytest.approx(1.0)
    assert "NON_FUNCTIONING_DISTRACTOR" in q1.flags
    key_opt = next(o for o in q1.options if o.is_key)
    assert key_opt.point_biserial > 0
    chosen = [o for o in q1.options if not o.is_key and o.n_chosen]
    assert all(o.point_biserial < 0 for o in chosen)
    assert next(o for o in q1.options if o.option_id == "D").point_biserial == 0.0
    assert key_opt.mean_rest_score > max(
        o.mean_rest_score
        for o in q1.options
        if not o.is_key and o.mean_rest_score is not None
    )


def test_key_suspect_when_distractor_attracts_strong():
    # Key says A, but strong students systematically pick B on q1.
    choices = []
    for i in range(40):
        strong = i >= 20
        choices.append(
            ["B" if strong else "A", "A" if strong else "B", "A" if strong else "B"]
        )
    q1 = analyze_choices(choices, ["A", "A", "A"]).items[0]
    assert "KEY_SUSPECT" in q1.flags
    assert q1.verdict == "DISCARD"


def test_blank_choices_are_missing_not_wrong():
    choices, key = mcq_class()
    choices[0][0] = None
    choices[1][0] = None
    result = analyze_choices(choices, key)
    assert result.items[0].n == 38
    assert result.items[0].n_missing == 2
    assert result.n_complete_cases == 38


# --- missing / small samples / validation ---------------------------------


def test_missing_scores_excluded_pairwise():
    scores = graded_class()
    scores[0][0] = None
    result = analyze_responses(scores)
    assert result.items[0].n == 39 and result.items[0].n_missing == 1
    assert result.n_complete_cases == 39
    assert any("مكتملة" in w for w in result.warnings)


def test_small_sample_gets_no_verdict():
    result = analyze_responses([[1, 1], [1, 0], [0, 0], [0, 1], [1, 1]])
    assert all(it.verdict == "INSUFFICIENT_DATA" for it in result.items)
    assert result.warnings  # small-sample warning present


def test_item_with_no_responses():
    scores = [[None, i % 2] for i in range(20)]
    item = analyze_responses(scores).items[0]
    assert item.n == 0 and item.verdict == "INSUFFICIENT_DATA"
    assert item.flags == ["NO_RESPONSES"]


@pytest.mark.parametrize(
    "scores,kwargs",
    [
        ([], {}),
        ([[]], {}),
        ([[1, 0], [1]], {}),  # ragged
        ([[2, 0]] * 5, {}),  # above max
        ([[-1, 0]] * 5, {}),  # below 0
        ([[float("nan"), 0]] * 5, {}),
        ([[1, 0]] * 5, {"item_ids": ["x", "x"]}),  # duplicate ids
        ([[1, 0]] * 5, {"max_scores": [1]}),  # length mismatch
    ],
)
def test_invalid_matrices_raise(scores, kwargs):
    with pytest.raises(ValueError):
        analyze_responses(scores, **kwargs)


def test_invalid_choices_raise():
    with pytest.raises(ValueError):
        analyze_choices([["A"]], ["A", "B"])
    with pytest.raises(ValueError):
        analyze_choices([], ["A"])


# --- IRT seed + reporting ---------------------------------------------------


def test_irt_seed_direction_and_bounds():
    easy, hard = (
        analyze_responses(graded_class()).items[0],
        analyze_responses(graded_class()).items[3],
    )
    assert seed_irt_parameters(easy)["difficulty_b"] < 0  # p=.80
    assert seed_irt_parameters(hard)["difficulty_b"] > 0  # p=.20
    for item in (easy, hard):
        seed = seed_irt_parameters(item)
        assert 0.1 <= seed["discrimination_a"] <= 3.0
        assert -4.0 <= seed["difficulty_b"] <= 4.0


def test_irt_seed_negative_discrimination_floors_a():
    scores = [[0, 1, 1]] * 10 + [[1, 0, 0]] * 10
    item = analyze_responses(scores).items[0]
    assert seed_irt_parameters(item)["discrimination_a"] == 0.1


def test_report_dict_and_flagged_order():
    scores = [row + [1 - row[1]] for row in graded_class()]
    result = analyze_responses(scores, item_ids=["a", "b", "c", "d", "bad"])
    data = result.to_dict()
    assert data["n_students"] == 40 and data["n_items"] == 5
    assert sum(data["verdict_counts"].values()) == 5
    flagged = result.flagged_items()
    assert flagged and flagged[0].item_id == "bad"  # DISCARD first
    assert all(it.verdict != "RETAIN" for it in flagged)


def test_config_thresholds_are_respected():
    cfg = ItemAnalysisConfig(difficulty_ideal_max=0.50)
    item = analyze_responses(graded_class(), config=cfg).items[1]  # p=.60
    assert "TOO_EASY" in item.flags
