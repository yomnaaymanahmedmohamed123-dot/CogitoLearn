"""Pytest suite for add06 Teacher Concept Heatmap Aggregation.

Run from the add06 folder:  python -m pytest tests/ -q
"""

import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from teacher_heatmap import (
    HeatmapConfig,
    aggregate_heatmap,
    mastery_band,
    mastery_color,
    records_from_csv_text,
    records_from_state_store_json,
    synthetic_cohort,
)


def rec(s, c, p, misc=None):
    return {
        "student_id": s,
        "concept_id": c,
        "bkt_p_mastery": p,
        "diagnosed_misconceptions": misc or [],
    }


COHORT = [
    rec("S1", "limits", 0.96),
    rec("S1", "chain", 0.20, ["sign_error"]),
    rec("S2", "limits", 0.90),
    rec("S2", "chain", 0.30, ["sign_error"]),
    rec("S3", "limits", 0.60),
    rec("S3", "chain", 0.40),
    rec("S4", "limits", 0.98),  # S4 has no chain data -> missing cell
]


def stats(report, cid):
    return next(c for c in report.concept_stats if c.concept_id == cid)


# --- core aggregation ----------------------------------------------------


def test_matrix_shape_and_missing_cell_is_none_not_zero():
    r = aggregate_heatmap(COHORT)
    assert r.students == ["S1", "S2", "S3", "S4"]
    assert r.concepts == ["chain", "limits"]
    assert r.matrix["S4"]["chain"] is None
    assert r.matrix["S1"]["limits"] == 0.96
    assert r.cohort["n_filled_cells"] == 7 and r.cohort["fill_rate"] == 0.875


def test_concept_stats_mean_bands_status():
    r = aggregate_heatmap(COHORT)
    chain = stats(r, "chain")
    assert chain.n_students == 3 and chain.coverage == 0.75
    assert chain.mean == pytest.approx(0.30) and chain.median == 0.30
    assert chain.pct_unlearned == 1.0 and chain.pct_mastered == 0.0
    assert chain.status == "CRITICAL"
    limits = stats(r, "limits")
    assert limits.mean == pytest.approx(0.86) and limits.status == "STRONG"
    assert limits.pct_mastered == 0.5  # 0.96, 0.98 >= 0.95
    assert limits.q1 == pytest.approx(0.825) and limits.q3 == pytest.approx(0.965)


def test_priority_ranks_weakest_covered_concept_first():
    r = aggregate_heatmap(COHORT)
    assert r.priority_concepts[0] == "chain"
    assert stats(r, "chain").reteach_priority == pytest.approx(0.70 * 0.75)


def test_alerts_critical_and_misconceptions():
    r = aggregate_heatmap(COHORT)
    kinds = {(a.kind, a.concept_id) for a in r.alerts}
    assert ("CRITICAL_CONCEPT", "chain") in kinds
    assert stats(r, "chain").top_misconceptions == [("sign_error", 2)]


def test_student_stats_weakest_and_at_risk():
    r = aggregate_heatmap(COHORT)
    s1 = next(s for s in r.student_stats if s.student_id == "S1")
    assert s1.at_risk_count == 1 and s1.mastered_count == 1
    assert s1.weakest_concepts[0] == ("chain", 0.20)
    assert r.cohort["students_at_risk"] == 3


def test_polarised_concept_alert():
    recs = [rec(f"S{i}", "series", 0.97 if i % 2 else 0.15) for i in range(8)]
    r = aggregate_heatmap(recs)
    assert stats(r, "series").mean == pytest.approx(0.56)
    assert any(a.kind == "POLARISED_CONCEPT" for a in r.alerts)
    assert not any(a.kind == "CRITICAL_CONCEPT" for a in r.alerts)


def test_low_coverage_and_no_data_concepts():
    r = aggregate_heatmap(COHORT, concept_order=["limits", "chain", "ghost"])
    assert stats(r, "ghost").status == "NO_DATA"
    assert stats(r, "ghost").mean is None
    assert "ghost" not in r.priority_concepts
    assert any(a.kind == "NO_DATA" and a.concept_id == "ghost" for a in r.alerts)
    sparse = [rec("S1", "rare", 0.9)] + [
        rec(f"S{i}", "common", 0.9) for i in range(1, 7)
    ]
    r2 = aggregate_heatmap(sparse)
    assert any(a.kind == "LOW_COVERAGE" and a.concept_id == "rare" for a in r2.alerts)


def test_concept_order_and_labels_preserved():
    r = aggregate_heatmap(
        COHORT,
        concept_order=["limits", "chain"],
        concept_labels={"chain": "Chain rule"},
    )
    assert r.concepts == ["limits", "chain"]
    assert stats(r, "chain").label == "Chain rule"


def test_empty_input_is_empty_report_not_crash():
    r = aggregate_heatmap([])
    assert (
        r.students == []
        and r.concepts == []
        and r.cohort["overall_mean_mastery"] is None
    )


# --- input flexibility / validation ---------------------------------------


def test_object_records_and_mastery_aliases():
    objs = [
        SimpleNamespace(
            student_id="S1",
            concept_id="c",
            bkt_p_mastery=0.8,
            diagnosed_misconceptions=[],
        ),
        {"student_id": "S2", "concept_id": "c", "mastery": 0.4},
    ]
    r = aggregate_heatmap(objs)
    assert stats(r, "c").mean == pytest.approx(0.6)


@pytest.mark.parametrize(
    "bad",
    [
        [{"student_id": "", "concept_id": "c", "bkt_p_mastery": 0.5}],
        [{"student_id": "S1", "concept_id": "c", "bkt_p_mastery": 1.2}],
        [{"student_id": "S1", "concept_id": "c", "bkt_p_mastery": float("nan")}],
        [{"student_id": "S1", "concept_id": "c"}],
        [{"student_id": "S1", "concept_id": "c", "bkt_p_mastery": True}],
    ],
)
def test_invalid_records_raise(bad):
    with pytest.raises(ValueError):
        aggregate_heatmap(bad)


def test_duplicate_policies():
    dup = [rec("S1", "c", 0.2), rec("S1", "c", 0.8)]
    assert aggregate_heatmap(dup).matrix["S1"]["c"] == 0.8  # last wins
    mean_cfg = HeatmapConfig(duplicate_policy="mean")
    assert aggregate_heatmap(dup, mean_cfg).matrix["S1"]["c"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        aggregate_heatmap(dup, HeatmapConfig(duplicate_policy="error"))


def test_config_validation():
    with pytest.raises(ValueError):
        HeatmapConfig(learning_threshold=0.97, mastered_threshold=0.95)
    with pytest.raises(ValueError):
        HeatmapConfig(duplicate_policy="first")


def test_state_store_json_adapter():
    dump = {
        "S1::limits": {
            "student_id": "S1",
            "concept_id": "limits",
            "bkt_p_mastery": 0.7,
            "diagnosed_misconceptions": [],
        },
        "S2::limits": {"bkt_p_mastery": 0.3},
    }  # ids only in the key
    r = aggregate_heatmap(records_from_state_store_json(dump))
    assert stats(r, "limits").mean == pytest.approx(0.5)


def test_csv_adapter_and_bad_csv():
    text = (
        "student_id,concept_id,bkt_p_mastery,diagnosed_misconceptions\n"
        "S1,chain,0.2,sign_error;unit_error\nS2,chain,0.4,\n"
    )
    r = aggregate_heatmap(records_from_csv_text(text))
    assert stats(r, "chain").mean == pytest.approx(0.3)
    assert dict(stats(r, "chain").top_misconceptions)["sign_error"] == 1
    with pytest.raises(ValueError):
        records_from_csv_text("a,b\n1,2\n")


# --- bands, colours, exports ----------------------------------------------


def test_mastery_band_thresholds_match_service4():
    assert mastery_band(0.95) == "MASTERED"
    assert mastery_band(0.50) == "LEARNING"
    assert mastery_band(0.4999) == "UNLEARNED"


def test_mastery_color_scale_and_missing():
    assert mastery_color(None) == "#e5e7eb"
    assert mastery_color(0.0) == "#d73027"
    assert mastery_color(0.5) == "#fecc5c"
    assert mastery_color(1.0) == "#1a9850"
    assert mastery_color(2.0) == mastery_color(1.0)  # clamped


def test_exports_csv_dict_cells():
    r = aggregate_heatmap(COHORT)
    lines = r.matrix_csv().strip().splitlines()
    assert lines[0] == "student_id,chain,limits"
    assert "S4,,0.9800" in lines  # missing stays blank
    assert "CRITICAL" in r.concept_summary_csv()
    d = r.to_dict()
    assert d["priority_concepts"][0] == "chain" and d["cohort"]["n_students"] == 4
    cells = r.cells()
    assert len(cells) == 8
    missing = next(
        c for c in cells if c["student_id"] == "S4" and c["concept_id"] == "chain"
    )
    assert missing["mastery"] is None and missing["band"] is None
    assert missing["color"] == "#e5e7eb"


def test_synthetic_cohort_is_deterministic_and_alerts_fire():
    a, b = synthetic_cohort(), synthetic_cohort()
    assert a == b and len(a) > 40
    r = aggregate_heatmap(a)
    kinds = {al.kind for al in r.alerts}
    assert "CRITICAL_CONCEPT" in kinds and "POLARISED_CONCEPT" in kinds
    assert r.priority_concepts[0] == "chain_rule"
