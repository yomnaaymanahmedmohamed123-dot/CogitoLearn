"""Tests for add05 Mastery-Aware RAG Reranking. Run: pytest -q (from add05 dir)."""

import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mastery_rerank import (
    Candidate,
    MasteryProfile,
    MasteryReranker,
    RerankConfig,
    candidate_from_point,
    rerank_points,
)


def point(chunk_id, score, concepts, text="..."):
    """Qdrant ScoredPoint look-alike, as RAGEngine.retrieve returns."""
    return SimpleNamespace(
        score=score,
        payload={"chunk_id": chunk_id, "text": text, "concept_ids": list(concepts)},
    )


PROFILE = MasteryProfile.from_mapping(
    {"recursion": 0.10, "loops": 0.95, "graphs": 0.40}
)


# --- core behaviour --------------------------------------------------------
def test_weak_concept_chunk_is_promoted_over_mastered_one():
    pts = [point(1, 0.90, ["loops"]), point(2, 0.85, ["recursion"])]
    out = MasteryReranker().rerank(pts, PROFILE)
    assert [r.chunk_id for r in out] == [2, 1]
    assert out[0].promoted_by == 1
    assert out[0].weakest_concept == "recursion"
    assert "promoted" in out[0].explanation


def test_relevance_still_wins_when_gap_is_large():
    pts = [point(1, 0.99, ["loops"]), point(2, 0.45, ["recursion"])]
    out = MasteryReranker(RerankConfig(alpha=0.9, beta=0.1)).rerank(pts, PROFILE)
    assert out[0].chunk_id == 1


def test_relevance_floor_blocks_weak_but_irrelevant_chunk():
    pts = [point(1, 0.90, ["loops"]), point(2, 0.20, ["recursion"])]
    out = MasteryReranker().rerank(pts, PROFILE)  # default floor 0.40
    assert [r.chunk_id for r in out] == [1]


def test_empty_or_missing_profile_keeps_original_order():
    pts = [point(1, 0.90, ["loops"]), point(2, 0.85, ["recursion"])]
    for profile in (None, MasteryProfile()):
        out = MasteryReranker().rerank(pts, profile)
        assert [r.chunk_id for r in out] == [1, 2]
        assert all(r.promoted_by == 0 for r in out)


def test_top_k_limits_results():
    pts = [point(i, 0.9 - i * 0.01, ["recursion"]) for i in range(6)]
    out = MasteryReranker(RerankConfig(top_k=3)).rerank(pts, PROFILE)
    assert len(out) == 3


def test_unknown_concept_uses_bkt_prior():
    # 'sorting' unseen -> mastery 0.15 -> weakness 0.85, beats mastered loops
    pts = [point(1, 0.88, ["loops"]), point(2, 0.86, ["sorting"])]
    out = MasteryReranker().rerank(pts, PROFILE)
    assert out[0].chunk_id == 2
    assert out[0].weakest_concept_mastery == pytest.approx(0.15)


def test_untagged_chunk_ranked_by_relevance_only():
    pts = [point(1, 0.95, []), point(2, 0.60, ["loops"])]
    out = MasteryReranker().rerank(pts, PROFILE)
    assert out[0].chunk_id == 1
    assert out[0].chunk_weakness == 0.0
    assert "no concept tags" in out[0].explanation


# --- diversity (MMR) -------------------------------------------------------
def test_mmr_avoids_repeating_same_weak_concept():
    pts = [
        point(1, 0.90, ["recursion"]),
        point(2, 0.89, ["recursion"]),
        point(3, 0.88, ["graphs"]),
    ]
    cfg = RerankConfig(top_k=2, diversity_lambda=0.5)
    out = MasteryReranker(cfg).rerank(pts, PROFILE)
    assert [r.chunk_id for r in out] == [1, 3]  # 2nd slot goes to graphs


def test_diversity_off_allows_repeats():
    pts = [
        point(1, 0.90, ["recursion"]),
        point(2, 0.89, ["recursion"]),
        point(3, 0.88, ["graphs"]),
    ]
    cfg = RerankConfig(top_k=2, diversity_lambda=0.0)
    out = MasteryReranker(cfg).rerank(pts, PROFILE)
    assert [r.chunk_id for r in out] == [1, 2]


# --- prerequisites ---------------------------------------------------------
def test_prerequisite_weakness_boosts_chunk():
    # Student mastered 'trees' itself but is weak in its prerequisite 'recursion'
    profile = MasteryProfile.from_mapping(
        {"trees": 0.95, "recursion": 0.05, "loops": 0.95}
    )
    pts = [point(1, 0.90, ["loops"]), point(2, 0.88, ["trees"])]
    plain = MasteryReranker().rerank(pts, profile)
    with_pre = MasteryReranker(prerequisites={"trees": ["recursion"]}).rerank(
        pts, profile
    )
    assert plain[0].chunk_id == 1
    assert with_pre[0].chunk_id == 2


# --- aggregation / config --------------------------------------------------
def test_mean_aggregation_dilutes_single_weak_concept():
    pts = [point(1, 0.90, ["loops", "recursion"]), point(2, 0.90, ["graphs"])]
    mx = MasteryReranker(RerankConfig(aggregation="max", diversity_lambda=0)).rerank(
        pts, PROFILE
    )
    mn = MasteryReranker(RerankConfig(aggregation="mean", diversity_lambda=0)).rerank(
        pts, PROFILE
    )
    assert mx[0].chunk_id == 1 and mn[0].chunk_id == 2


def test_invalid_config_rejected():
    with pytest.raises(ValueError):
        RerankConfig(alpha=0, beta=0)
    with pytest.raises(ValueError):
        RerankConfig(aggregation="median")
    with pytest.raises(ValueError):
        RerankConfig(top_k=0)


def test_mastery_values_clamped():
    p = MasteryProfile.from_mapping({"a": 1.7, "b": -0.3})
    assert p.p_mastery("a") == 1.0 and p.p_mastery("b") == 0.0


def test_deterministic_tie_break_by_original_rank():
    pts = [point(i, 0.80, ["graphs"]) for i in (5, 3, 9)]
    out = MasteryReranker(RerankConfig(diversity_lambda=0)).rerank(pts, PROFILE)
    assert [r.chunk_id for r in out] == [5, 3, 9]


# --- adapters / integration shapes ----------------------------------------
def test_profile_from_student_states_objects_and_dicts():
    states = [
        SimpleNamespace(
            concept_id="recursion", bkt_p_mastery=0.2
        ),  # contracts.py shape
        {"concept_id": "loops", "bkt_p_mastery": 0.9},
        {"concept_id": "broken"},  # skipped, no crash
    ]
    p = MasteryProfile.from_student_states(states)
    assert p.p_mastery("recursion") == 0.2 and p.p_mastery("loops") == 0.9
    assert "broken" not in p.mastery


def test_candidate_adapter_payload_variants():
    a = candidate_from_point(point(7, 0.7, ["x", "y"]))
    assert a.chunk_id == 7 and a.concept_ids == ("x", "y")
    b = candidate_from_point(
        {
            "score": 0.6,
            "payload": {
                "chunk_id": 8,
                "text": "t",
                "extra_metadata": {"concept_ids": ["z"]},
            },
        }
    )
    assert b.concept_ids == ("z",)
    c = candidate_from_point(
        {"score": 0.6, "payload": {"chunk_id": 9, "concept_id": "w"}}
    )
    assert c.concept_ids == ("w",)


def test_rerank_points_returns_original_objects_untouched():
    pts = [point(1, 0.90, ["loops"]), point(2, 0.85, ["recursion"])]
    out = rerank_points(pts, PROFILE)
    assert out[0] is pts[1] and out[1] is pts[0]  # same objects, new order
    assert pts[0].payload["concept_ids"] == ["loops"]  # inputs not mutated


def test_breakdown_is_complete_and_consistent():
    pts = [point(1, 0.90, ["loops"]), point(2, 0.85, ["recursion"])]
    r = MasteryReranker().rerank(pts, PROFILE)[0]
    b = r.breakdown()
    assert b["chunk_id"] == 2 and b["weakest_concept"] == "recursion"
    assert b["final_score"] == pytest.approx(
        0.7 * b["relevance_norm"] + 0.3 * b["chunk_weakness"], abs=1e-5
    )


def test_empty_input_and_all_below_floor():
    assert MasteryReranker().rerank([], PROFILE) == []
    assert MasteryReranker().rerank([point(1, 0.1, ["recursion"])], PROFILE) == []


def test_candidate_dataclass_input():
    cands = [Candidate(1, 0.9, ("loops",)), Candidate(2, 0.85, ("recursion",))]
    out = MasteryReranker().rerank(cands, PROFILE)
    assert [r.chunk_id for r in out] == [2, 1]
