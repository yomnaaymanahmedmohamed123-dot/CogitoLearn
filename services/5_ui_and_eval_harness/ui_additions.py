"""Wiring facade: Service 5 additions.

add06 teacher heatmap aggregation (cohort mastery -> what to reteach
first) and add15 synthetic-learner simulation (benchmark / ablation
base, driven against the coordinator by Yomna's final integration).
"""

from __future__ import annotations

from typing import Any, Iterable

from common.additions_loader import load_addition

_SVC = "5_ui_and_eval_harness"


def teacher_heatmap(records: Iterable[Any], **kwargs):
    m = load_addition(_SVC, "add06_teacher_heatmap", "teacher_heatmap.py")
    return m.TeacherHeatmapAggregator(**kwargs).aggregate(list(records))


def synthetic_learner_simulation(config: Any = None):
    m = load_addition(_SVC, "add15_synthetic_learner", "synthetic_learner.py")
    return m.simulate(config or m.SimulationConfig())
