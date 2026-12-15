"""Tests for addition 12: IRT CAT next-item selector (2PL).

Run from this directory:  python -m pytest -q test_irt_cat_selector.py
"""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from irt_cat_selector import (
    CATSelector,
    ItemCandidate,
    expected_information,
    fisher_information,
    prob_correct,
    select_next_item,
    should_stop,
)


def bank():
    return [
        ItemCandidate("easy", "algebra", discrimination=1.2, difficulty=-2.0),
        ItemCandidate("match", "algebra", discrimination=1.2, difficulty=0.8),
        ItemCandidate("hard", "algebra", discrimination=1.2, difficulty=2.5),
    ]


# --- 2PL maths ---------------------------------------------------------


def test_prob_correct_at_difficulty_is_half():
    assert prob_correct(0.3, 1.5, 0.3) == pytest.approx(0.5)


def test_prob_correct_monotonic_and_extremes_are_stable():
    probs = [prob_correct(t, 1.0, 0.0) for t in (-2, -1, 0, 1, 2)]
    assert probs == sorted(probs)
    assert prob_correct(100.0, 3.0, -4.0) == pytest.approx(1.0)
    assert prob_correct(-100.0, 3.0, 4.0) == pytest.approx(0.0)


def test_fisher_information_peaks_at_difficulty_with_value_a_squared_over_4():
    item = ItemCandidate("i", "c", discrimination=1.5, difficulty=0.5)
    assert fisher_information(0.5, item) == pytest.approx(1.5**2 / 4)
    assert fisher_information(0.5, item) > fisher_information(3.0, item) > 0
    # Symmetric around b.
    assert fisher_information(0.0, item) == pytest.approx(fisher_information(1.0, item))


def test_expected_information_with_zero_se_equals_point_information():
    item = ItemCandidate("i", "c", discrimination=2.0, difficulty=0.4)
    assert expected_information(0.1, 0.0, item) == fisher_information(0.1, item)


def test_expected_information_discounts_narrow_peak_more():
    narrow = ItemCandidate("n", "c", discrimination=3.0, difficulty=0.0)
    broad = ItemCandidate("b", "c", discrimination=1.0, difficulty=0.0)
    narrow_ratio = expected_information(0.0, 1.0, narrow) / fisher_information(
        0.0, narrow
    )
    broad_ratio = expected_information(0.0, 1.0, broad) / fisher_information(0.0, broad)
    assert 0 < narrow_ratio < broad_ratio < 1
    # And it decreases as uncertainty grows.
    assert expected_information(0.0, 0.2, narrow) > expected_information(
        0.0, 1.0, narrow
    )


# --- core selection ----------------------------------------------------


def test_selects_item_matched_to_theta():
    result = CATSelector().select(0.8, bank())
    assert result is not None
    assert result.item.item_id == "match"
    assert result.p_correct == pytest.approx(0.5)
    assert result.relaxations == ()
    assert result.n_candidates == 3
    assert "match" in result.explanation


def test_higher_discrimination_wins_at_same_difficulty():
    items = [
        ItemCandidate("low_a", "c", discrimination=0.8, difficulty=0.0),
        ItemCandidate("high_a", "c", discrimination=1.8, difficulty=0.0),
    ]
    assert select_next_item(0.0, items).item.item_id == "high_a"


def test_used_items_are_excluded_and_bank_exhaustion_returns_none():
    sel = CATSelector()
    assert sel.select(0.8, bank(), used_item_ids={"match"}).item.item_id != "match"
    assert sel.select(0.8, bank(), used_item_ids={"easy", "match", "hard"}) is None
    assert sel.select(0.0, []) is None


def test_deterministic_tie_break_by_item_id():
    items = [
        ItemCandidate("z_item", "c", discrimination=1.0, difficulty=0.0),
        ItemCandidate("a_item", "c", discrimination=1.0, difficulty=0.0),
    ]
    assert CATSelector().select(0.0, items).item.item_id == "a_item"
    assert CATSelector().select(0.0, list(reversed(items))).item.item_id == "a_item"


def test_rank_returns_eligible_items_best_first():
    ranked = CATSelector().rank(0.8, bank(), used_item_ids={"easy"})
    assert [r.item.item_id for r in ranked] == ["match", "hard"]
    assert ranked[0].expected_information >= ranked[1].expected_information


def test_expected_se_after_shrinks():
    result = CATSelector().select(0.0, bank(), se=1.0)
    assert result.expected_se_after is not None
    assert 0 < result.expected_se_after < 1.0
    assert CATSelector().select(0.0, bank(), se=0.0).expected_se_after is None


def test_accepts_dict_and_irtitem_like_bank_entries():
    dict_bank = [
        {"item_id": "d1", "concept_id": "c", "a": 1.0, "b": -2.0},
        {"id": "d2", "concept": "c", "discrimination": 1.0, "difficulty": 0.0},
    ]
    assert CATSelector().select(0.0, dict_bank).item.item_id == "d2"
    # Duck-typed like irt_engine.irt_model.IRTItem.
    obj_bank = [
        SimpleNamespace(
            item_id="o1", concept_id="c", discrimination=1.0, difficulty=0.0
        )
    ]
    assert CATSelector().select(0.0, obj_bank).item.item_id == "o1"


# --- constraints ---------------------------------------------------------


def test_concept_quota_prefers_deficit_concept():
    items = [
        ItemCandidate("alg_best", "algebra", discrimination=1.5, difficulty=0.0),
        ItemCandidate("geo_ok", "geometry", discrimination=1.0, difficulty=0.0),
    ]
    sel = CATSelector(concept_targets={"algebra": 0.5, "geometry": 0.5})
    # Algebra already over-represented (3 of 3): geometry is due.
    result = sel.select(0.0, items, concept_counts={"algebra": 3, "geometry": 0})
    assert result.item.item_id == "geo_ok"
    # Balanced counts: pure information decides again within the deficit tie.
    result = sel.select(0.0, items, concept_counts={"algebra": 1, "geometry": 1})
    assert result.item.item_id == "alg_best"


def test_concept_quota_relaxed_when_no_deficit_concept_items_remain():
    items = [ItemCandidate("alg_only", "algebra", discrimination=1.0, difficulty=0.0)]
    sel = CATSelector(concept_targets={"algebra": 0.5, "geometry": 0.5})
    result = sel.select(0.0, items, concept_counts={"algebra": 5, "geometry": 0})
    assert result.item.item_id == "alg_only"
    assert result.relaxations == ("concept_quota",)


def test_exposure_cap_excludes_overexposed_item():
    items = [
        ItemCandidate("popular", "c", discrimination=1.5, difficulty=0.0),
        ItemCandidate("fresh", "c", discrimination=1.0, difficulty=0.0),
    ]
    sel = CATSelector(max_exposure_rate=0.25)
    result = sel.select(
        0.0, items, exposure_counts={"popular": 40, "fresh": 2}, total_sessions=100
    )
    assert result.item.item_id == "fresh"
    # Without session history the cap cannot bite.
    assert sel.select(0.0, items).item.item_id == "popular"


def test_exposure_cap_relaxed_rather_than_returning_nothing():
    items = [ItemCandidate("only", "c", discrimination=1.0, difficulty=0.0)]
    sel = CATSelector(max_exposure_rate=0.1)
    result = sel.select(0.0, items, exposure_counts={"only": 90}, total_sessions=100)
    assert result.item.item_id == "only"
    assert "exposure_cap" in result.relaxations


def test_enemy_items_never_co_occur_and_are_never_relaxed():
    items = [
        ItemCandidate("used_one", "c", discrimination=1.0, difficulty=-1.0),
        ItemCandidate("enemy_best", "c", discrimination=2.0, difficulty=0.0),
        ItemCandidate("allowed", "c", discrimination=1.0, difficulty=0.0),
    ]
    sel = CATSelector(enemy_pairs=[("used_one", "enemy_best")])
    result = sel.select(0.0, items, used_item_ids={"used_one"})
    assert result.item.item_id == "allowed"
    # Even with quota+exposure pressure, the enemy stays banned.
    sel2 = CATSelector(
        concept_targets={"other": 1.0},
        max_exposure_rate=0.01,
        enemy_pairs=[("used_one", "enemy_best")],
    )
    result2 = sel2.select(
        0.0,
        items,
        used_item_ids={"used_one"},
        exposure_counts={"allowed": 99},
        total_sessions=100,
    )
    assert result2.item.item_id == "allowed"


def test_randomesque_top_k_is_seeded_and_within_top_k():
    items = [
        ItemCandidate(f"i{n}", "c", discrimination=1.0 + 0.1 * n, difficulty=0.0)
        for n in range(6)
    ]
    top3 = {r.item.item_id for r in CATSelector().rank(0.0, items)[:3]}
    picks_a = [CATSelector(top_k=3, seed=42).select(0.0, items).item.item_id]
    picks_b = [CATSelector(top_k=3, seed=42).select(0.0, items).item.item_id]
    assert picks_a == picks_b  # reproducible
    sel = CATSelector(top_k=3, seed=7)
    seen = {sel.select(0.0, items).item.item_id for _ in range(30)}
    assert seen <= top3
    assert len(seen) > 1  # actually randomises


# --- stopping rule -------------------------------------------------------


def test_should_stop_rules():
    assert should_stop(0.25, 8).stop is True  # SE target met
    assert should_stop(0.25, 3).stop is False  # but before min_items
    assert should_stop(0.90, 20).stop is True  # max items always stops
    assert should_stop(0.90, 10).stop is False
    assert "SE" in should_stop(0.25, 8).reason


# --- validation ------------------------------------------------------------


def test_validation_errors():
    with pytest.raises(ValueError):
        ItemCandidate("x", "c", discrimination=0.0)
    with pytest.raises(ValueError):
        ItemCandidate("x", "c", discrimination=-1.0)
    with pytest.raises(ValueError):
        ItemCandidate("x", "c", difficulty=math.inf)
    with pytest.raises(ValueError):
        CATSelector().select(math.nan, bank())
    with pytest.raises(ValueError):
        CATSelector().select(0.0, bank(), se=-0.1)
    with pytest.raises(ValueError):  # duplicate ids
        CATSelector().select(0.0, bank() + bank()[:1])
    with pytest.raises(ValueError):
        CATSelector(top_k=0)
    with pytest.raises(ValueError):
        CATSelector(max_exposure_rate=1.5)
    with pytest.raises(ValueError):
        CATSelector(concept_targets={"a": 0.0})
    with pytest.raises(ValueError):
        CATSelector(enemy_pairs=[("x", "x")])
    with pytest.raises(ValueError):
        should_stop(0.3, 5, min_items=10, max_items=5)


def test_simulated_session_tracks_true_theta_without_repeats():
    """Deterministic mini-CAT: responses from a known theta via a fixed
    pseudo-random stream; selected difficulties should move toward it."""
    import random

    rng = random.Random(3)
    true_theta = 1.0
    items = [
        ItemCandidate(f"b{i}", "c", discrimination=1.3, difficulty=-2.0 + 0.35 * i)
        for i in range(16)
    ]
    sel = CATSelector()
    used, difficulties = [], []
    theta_hat, se = 0.0, 1.0
    for _ in range(10):
        result = sel.select(theta_hat, items, se=se, used_item_ids=used)
        assert result is not None
        used.append(result.item.item_id)
        difficulties.append(result.item.difficulty)
        correct = rng.random() < prob_correct(
            true_theta, result.item.discrimination, result.item.difficulty
        )
        # Crude theta update for the simulation only (real system uses
        # AbilityEstimator): nudge toward the item difficulty on success.
        theta_hat += 0.35 if correct else -0.35
        se = result.expected_se_after or se
    assert len(set(used)) == len(used) == 10
    assert difficulties[-1] > difficulties[0]  # items got harder as theta rose
