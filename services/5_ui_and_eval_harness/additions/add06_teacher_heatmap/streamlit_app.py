"""Standalone Streamlit demo for add06 Teacher Concept Heatmap.

Run:  streamlit run streamlit_app.py
Uses synthetic demo data by default; upload a CSV
(student_id, concept_id, bkt_p_mastery[, diagnosed_misconceptions])
to see a real cohort. Requires streamlit + pandas (already in the
project requirements); the aggregation module itself is stdlib-only.
"""

import pandas as pd
import streamlit as st
from teacher_heatmap import (
    aggregate_heatmap,
    records_from_csv_text,
    synthetic_cohort,
)


def render_teacher_heatmap(records, concept_labels=None) -> None:
    """Render the heatmap panel. Importable into the main CogitoLearn app:
    call this inside a tab/page with records from StudentStateStore."""
    report = aggregate_heatmap(records, concept_labels=concept_labels)
    cohort = report.cohort

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Students", cohort["n_students"])
    c2.metric("Concepts", cohort["n_concepts"])
    mean = cohort["overall_mean_mastery"]
    c3.metric("Cohort mean mastery", "—" if mean is None else f"{mean:.0%}")
    c4.metric("Students at risk", cohort["students_at_risk"])

    for alert in report.alerts:
        (st.error if alert.severity == "high" else st.warning)(alert.message)

    st.subheader("Student × concept mastery")
    matrix = pd.DataFrame(
        [[report.matrix[s][c] for c in report.concepts] for s in report.students],
        index=report.students,
        columns=[report.concept_labels[c] for c in report.concepts],
    )
    try:  # colour scale needs matplotlib; fall back to plain numbers
        st.dataframe(
            matrix.style.background_gradient(cmap="RdYlGn", vmin=0.0, vmax=1.0).format(
                "{:.0%}", na_rep="—"
            ),
            use_container_width=True,
        )
    except Exception:  # noqa: BLE001 -- any styling failure falls back to plain table
        st.dataframe(matrix, use_container_width=True)

    st.subheader("Concept summary (reteach priority order)")
    by_id = {c.concept_id: c for c in report.concept_stats}
    rows = [
        {
            "Concept": by_id[cid].label,
            "Status": by_id[cid].status,
            "Mean": by_id[cid].mean,
            "Median": by_id[cid].median,
            "Coverage": by_id[cid].coverage,
            "% mastered": by_id[cid].pct_mastered,
            "% at risk": by_id[cid].pct_unlearned,
            "Top misconceptions": "; ".join(
                f"{m} ({n})" for m, n in by_id[cid].top_misconceptions
            ),
        }
        for cid in report.priority_concepts
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.bar_chart(
        pd.DataFrame(
            {"mean mastery": [by_id[cid].mean for cid in report.priority_concepts]},
            index=[by_id[cid].label for cid in report.priority_concepts],
        )
    )

    st.download_button(
        "Download matrix CSV",
        report.matrix_csv(),
        "concept_heatmap_matrix.csv",
        "text/csv",
    )
    st.download_button(
        "Download concept summary CSV",
        report.concept_summary_csv(),
        "concept_heatmap_summary.csv",
        "text/csv",
    )


def main() -> None:
    """Streamlit page: upload or demo cohort, heatmap, summary, alerts."""
    st.set_page_config(
        page_title="CogitoLearn — Teacher Concept Heatmap", layout="wide"
    )
    st.title("Teacher Concept Heatmap")
    st.caption("Cohort BKT mastery per concept — weakest concepts first.")
    uploaded = st.file_uploader("Upload cohort CSV (optional)", type="csv")
    if uploaded is not None:
        try:
            records = records_from_csv_text(uploaded.read().decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            st.error(f"Could not parse CSV: {exc}")
            return
    else:
        st.info("Showing synthetic demo data — upload a CSV for a real cohort.")
        records = synthetic_cohort()
    render_teacher_heatmap(records)


if __name__ == "__main__":
    main()
