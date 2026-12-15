"""Teacher Concept Heatmap Aggregation for CogitoLearn (addition add06).

Aggregates per-student, per-concept BKT mastery (``bkt_p_mastery`` in [0, 1],
as produced by Service 4's ``StudentConceptMastery`` / ``StudentStateStore``)
into a cohort-level heatmap a teacher can act on:

* student x concept mastery matrix (missing cells stay ``None``, never 0),
* per-concept statistics (mean/median/quartiles/spread, band shares,
  coverage, misconception counts, status, reteach priority),
* per-student summaries (mean, weakest concepts, at-risk count),
* cohort summary + alerts (critical concepts, low coverage, polarised
  concepts where the mean hides two sub-populations),
* flat heatmap cells with a red->amber->green colour per cell, plus
  dict/CSV exports for Streamlit, pandas or a spreadsheet.

Pure standard library: no pandas/numpy/Streamlit import, so the module can
be unit-tested anywhere and dropped into the existing app without new deps.
Input records may be dicts or objects (e.g. pydantic ``StudentConceptMastery``)
exposing ``student_id``, ``concept_id`` and one of ``bkt_p_mastery`` /
``p_mastery`` / ``mastery``; ``diagnosed_misconceptions`` is optional.

Band thresholds match Service 4's BKT classification by default:
MASTERED >= 0.95, LEARNING >= 0.50, otherwise UNLEARNED (at risk).
"""

from __future__ import annotations

import csv
import io
import math
import random
import statistics
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from itertools import pairwise
from typing import Any

__all__ = [
    "ConceptStats",
    "HeatmapAlert",
    "HeatmapConfig",
    "HeatmapReport",
    "StudentStats",
    "TeacherHeatmapAggregator",
    "aggregate_heatmap",
    "mastery_band",
    "mastery_color",
    "records_from_csv_text",
    "records_from_state_store_json",
    "synthetic_cohort",
]

_MASTERY_FIELDS = ("bkt_p_mastery", "p_mastery", "mastery")
_MISSING_COLOR = "#e5e7eb"


@dataclass(frozen=True)
class HeatmapConfig:
    """Mastery-band thresholds and alert cut-offs (Service 4 defaults)."""

    mastered_threshold: float = 0.95  # Service 4 BKT MASTERED cut
    learning_threshold: float = 0.50  # Service 4 BKT LEARNING cut
    critical_mean: float = 0.50  # concept mean below this -> critical
    weak_mean: float = 0.65
    strong_mean: float = 0.85
    min_students_for_alert: int = 3  # don't alert on 1-2 data points
    low_coverage: float = 0.60  # share of cohort with data
    polarised_stdev: float = 0.30  # spread flag (with both tails present)
    duplicate_policy: str = "last"  # "last" | "mean" | "error"

    def __post_init__(self) -> None:
        if not (0.0 < self.learning_threshold < self.mastered_threshold <= 1.0):
            raise ValueError("need 0 < learning_threshold < mastered_threshold <= 1")
        if self.duplicate_policy not in ("last", "mean", "error"):
            raise ValueError("duplicate_policy must be 'last', 'mean' or 'error'")
        if self.min_students_for_alert < 1:
            raise ValueError("min_students_for_alert must be >= 1")


def mastery_band(p: float, config: HeatmapConfig = HeatmapConfig()) -> str:
    """MASTERED / LEARNING / UNLEARNED band for a mastery probability."""
    if p >= config.mastered_threshold:
        return "MASTERED"
    if p >= config.learning_threshold:
        return "LEARNING"
    return "UNLEARNED"


def mastery_color(p: float | None) -> str:
    """Red (0) -> amber (0.5) -> green (1) hex colour; grey when missing."""
    if p is None:
        return _MISSING_COLOR
    p = max(0.0, min(1.0, float(p)))
    stops = [(0.0, (215, 48, 39)), (0.5, (254, 204, 92)), (1.0, (26, 152, 80))]
    for (x0, c0), (x1, c1) in pairwise(stops):
        if p <= x1:
            t = 0.0 if x1 == x0 else (p - x0) / (x1 - x0)
            rgb = tuple(round(a + t * (b - a)) for a, b in zip(c0, c1))
            return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
    return "#1a9850"


@dataclass
class ConceptStats:
    """Per-concept cohort aggregates: coverage, mean, spread, status."""

    concept_id: str
    label: str
    n_students: int  # students with data for this concept
    cohort_size: int
    coverage: float  # n_students / cohort_size
    mean: float | None
    median: float | None
    stdev: float | None  # population stdev; None when n == 0
    minimum: float | None
    maximum: float | None
    q1: float | None
    q3: float | None
    pct_mastered: float
    pct_learning: float
    pct_unlearned: float  # at-risk share
    status: str  # NO_DATA|CRITICAL|WEAK|DEVELOPING|STRONG|MASTERED
    reteach_priority: float  # (1-mean)*coverage; 0 when no data
    top_misconceptions: list[tuple[str, int]] = field(default_factory=list)


@dataclass
class StudentStats:
    """Per-student aggregates across concepts, incl. weakest concepts."""

    student_id: str
    n_concepts: int
    mean_mastery: float | None
    mastered_count: int
    at_risk_count: int  # concepts below learning threshold
    weakest_concepts: list[tuple[str, float]] = field(default_factory=list)


@dataclass
class HeatmapAlert:
    """One teacher-facing alert (critical concept, low coverage, ...)."""

    kind: str  # CRITICAL_CONCEPT|LOW_COVERAGE|POLARISED_CONCEPT|NO_DATA
    concept_id: str
    message: str
    severity: str  # high|medium|low


@dataclass
class HeatmapReport:
    """Full heatmap result: matrix, per-concept/student stats, alerts."""

    students: list[str]
    concepts: list[str]
    concept_labels: dict[str, str]
    matrix: dict[str, dict[str, float | None]]  # student -> concept -> p|None
    concept_stats: list[ConceptStats]
    student_stats: list[StudentStats]
    priority_concepts: list[str]  # concept_ids, highest reteach priority first
    alerts: list[HeatmapAlert]
    cohort: dict[str, Any]

    # -- exports ---------------------------------------------------------
    def cells(self) -> list[dict[str, Any]]:
        """Flat cells for plotting (Plotly/Altair/HTML): one dict per cell."""
        cfg = HeatmapConfig()
        return [
            {
                "student_id": s,
                "concept_id": c,
                "concept_label": self.concept_labels.get(c, c),
                "mastery": self.matrix[s][c],
                "band": None
                if self.matrix[s][c] is None
                else mastery_band(self.matrix[s][c], cfg),
                "color": mastery_color(self.matrix[s][c]),
            }
            for s in self.students
            for c in self.concepts
        ]

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable dict form of the whole report."""
        return {
            "students": self.students,
            "concepts": self.concepts,
            "concept_labels": self.concept_labels,
            "matrix": self.matrix,
            "concept_stats": [asdict(c) for c in self.concept_stats],
            "student_stats": [asdict(s) for s in self.student_stats],
            "priority_concepts": self.priority_concepts,
            "alerts": [asdict(a) for a in self.alerts],
            "cohort": self.cohort,
        }

    def matrix_csv(self) -> str:
        """Student x concept mastery matrix as CSV text."""
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(
            ["student_id"] + [self.concept_labels.get(c, c) for c in self.concepts]
        )
        for s in self.students:
            w.writerow(
                [s]
                + [
                    "" if self.matrix[s][c] is None else f"{self.matrix[s][c]:.4f}"
                    for c in self.concepts
                ]
            )
        return out.getvalue()

    def concept_summary_csv(self) -> str:
        """Per-concept summary as CSV text, reteach-priority order."""
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(
            [
                "concept_id",
                "label",
                "n_students",
                "coverage",
                "mean",
                "median",
                "stdev",
                "pct_mastered",
                "pct_learning",
                "pct_unlearned",
                "status",
                "reteach_priority",
                "top_misconceptions",
            ]
        )
        for c in self.concept_stats:
            fmt = lambda v: "" if v is None else f"{v:.4f}"
            w.writerow(
                [
                    c.concept_id,
                    c.label,
                    c.n_students,
                    fmt(c.coverage),
                    fmt(c.mean),
                    fmt(c.median),
                    fmt(c.stdev),
                    fmt(c.pct_mastered),
                    fmt(c.pct_learning),
                    fmt(c.pct_unlearned),
                    c.status,
                    fmt(c.reteach_priority),
                    "; ".join(f"{m} ({n})" for m, n in c.top_misconceptions),
                ]
            )
        return out.getvalue()


def _field(record: Any, names: Sequence[str]) -> Any:
    for name in names:
        if isinstance(record, Mapping) and name in record and record[name] is not None:
            return record[name]
        if not isinstance(record, Mapping) and getattr(record, name, None) is not None:
            return getattr(record, name)
    return None


def _quantile(sorted_vals: list[float], q: float) -> float:
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return sorted_vals[int(pos)]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


class TeacherHeatmapAggregator:
    """Aggregates mastery records into a HeatmapReport."""

    def __init__(self, config: HeatmapConfig | None = None):
        self.config = config or HeatmapConfig()

    def aggregate(
        self,
        records: Iterable[Any],
        *,
        concept_order: Sequence[str] | None = None,
        student_order: Sequence[str] | None = None,
        concept_labels: Mapping[str, str] | None = None,
        weakest_per_student: int = 3,
        top_misconceptions: int = 3,
    ) -> HeatmapReport:
        """Build the report from mastery records (dicts or contract objects)."""
        cfg = self.config
        # Collect (student, concept) -> [masteries], misconceptions per concept.
        values: dict[tuple[str, str], list[float]] = {}
        misconceptions: dict[str, Counter] = {}
        seen_students: list[str] = []
        seen_concepts: list[str] = []
        for i, rec in enumerate(records):
            sid, cid = _field(rec, ("student_id",)), _field(rec, ("concept_id",))
            p = _field(rec, _MASTERY_FIELDS)
            if not sid or not isinstance(sid, str) or not sid.strip():
                raise ValueError(f"record {i}: missing/invalid student_id")
            if not cid or not isinstance(cid, str) or not cid.strip():
                raise ValueError(f"record {i}: missing/invalid concept_id")
            if p is None or isinstance(p, bool) or not isinstance(p, (int, float)):
                raise ValueError(f"record {i} ({sid}/{cid}): mastery must be a number")
            p = float(p)
            if math.isnan(p) or not (0.0 <= p <= 1.0):
                raise ValueError(
                    f"record {i} ({sid}/{cid}): mastery {p} outside [0, 1]"
                )
            sid, cid = sid.strip(), cid.strip()
            key = (sid, cid)
            if key in values and cfg.duplicate_policy == "error":
                raise ValueError(f"duplicate record for student={sid} concept={cid}")
            values.setdefault(key, []).append(p)
            for m in _field(rec, ("diagnosed_misconceptions", "misconceptions")) or []:
                if isinstance(m, str) and m.strip():
                    misconceptions.setdefault(cid, Counter())[m.strip()] += 1
            if sid not in seen_students:
                seen_students.append(sid)
            if cid not in seen_concepts:
                seen_concepts.append(cid)

        def ordered(seen: list[str], explicit: Sequence[str] | None) -> list[str]:
            """Declared order first (kept even without data), then the rest sorted."""
            if not explicit:
                return sorted(seen)
            head = list(explicit)  # keep declared order, even if no data yet
            return list(dict.fromkeys(head + sorted(set(seen) - set(head))))

        students = ordered(seen_students, student_order)
        concepts = ordered(seen_concepts, concept_order)
        labels = {c: (concept_labels or {}).get(c, c) for c in concepts}

        def resolve(vals: list[float]) -> float:
            """Collapse duplicate values for one cell per duplicate_policy."""
            return (
                statistics.fmean(vals) if cfg.duplicate_policy == "mean" else vals[-1]
            )

        matrix: dict[str, dict[str, float | None]] = {
            s: {
                c: (round(resolve(values[(s, c)]), 4) if (s, c) in values else None)
                for c in concepts
            }
            for s in students
        }

        concept_stats: list[ConceptStats] = []
        alerts: list[HeatmapAlert] = []
        for c in concepts:
            vals = sorted(matrix[s][c] for s in students if matrix[s][c] is not None)
            n, cohort_n = len(vals), len(students)
            coverage = (n / cohort_n) if cohort_n else 0.0
            if n == 0:
                concept_stats.append(
                    ConceptStats(
                        c,
                        labels[c],
                        0,
                        cohort_n,
                        0.0,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        0.0,
                        0.0,
                        0.0,
                        "NO_DATA",
                        0.0,
                        [],
                    )
                )
                alerts.append(
                    HeatmapAlert(
                        "NO_DATA",
                        c,
                        f"{labels[c]}: no mastery data for any student.",
                        "medium",
                    )
                )
                continue
            mean = statistics.fmean(vals)
            stdev = statistics.pstdev(vals) if n > 1 else 0.0
            bands = Counter(mastery_band(v, cfg) for v in vals)
            if mean < cfg.critical_mean:
                status = "CRITICAL"
            elif mean < cfg.weak_mean:
                status = "WEAK"
            elif mean < cfg.strong_mean:
                status = "DEVELOPING"
            elif mean < cfg.mastered_threshold:
                status = "STRONG"
            else:
                status = "MASTERED"
            concept_stats.append(
                ConceptStats(
                    concept_id=c,
                    label=labels[c],
                    n_students=n,
                    cohort_size=cohort_n,
                    coverage=round(coverage, 4),
                    mean=round(mean, 4),
                    median=round(statistics.median(vals), 4),
                    stdev=round(stdev, 4),
                    minimum=vals[0],
                    maximum=vals[-1],
                    q1=round(_quantile(vals, 0.25), 4),
                    q3=round(_quantile(vals, 0.75), 4),
                    pct_mastered=round(bands["MASTERED"] / n, 4),
                    pct_learning=round(bands["LEARNING"] / n, 4),
                    pct_unlearned=round(bands["UNLEARNED"] / n, 4),
                    status=status,
                    reteach_priority=round((1.0 - mean) * coverage, 4),
                    top_misconceptions=misconceptions.get(c, Counter()).most_common(
                        top_misconceptions
                    ),
                )
            )
            if status == "CRITICAL" and n >= cfg.min_students_for_alert:
                alerts.append(
                    HeatmapAlert(
                        "CRITICAL_CONCEPT",
                        c,
                        f"{labels[c]}: cohort mean mastery {mean:.2f} across {n} students "
                        f"({bands['UNLEARNED'] / n:.0%} below the learning threshold) — reteach first.",
                        "high",
                    )
                )
            if coverage < cfg.low_coverage and cohort_n >= cfg.min_students_for_alert:
                alerts.append(
                    HeatmapAlert(
                        "LOW_COVERAGE",
                        c,
                        f"{labels[c]}: data for only {n}/{cohort_n} students "
                        f"({coverage:.0%}) — mean may not represent the cohort.",
                        "medium",
                    )
                )
            if (
                stdev >= cfg.polarised_stdev
                and bands["MASTERED"]
                and bands["UNLEARNED"]
                and n >= cfg.min_students_for_alert
            ):
                alerts.append(
                    HeatmapAlert(
                        "POLARISED_CONCEPT",
                        c,
                        f"{labels[c]}: polarised cohort (stdev {stdev:.2f}; "
                        f"{bands['MASTERED']} mastered vs {bands['UNLEARNED']} unlearned) — "
                        f"consider splitting the group rather than reteaching everyone.",
                        "medium",
                    )
                )

        student_stats: list[StudentStats] = []
        for s in students:
            present = [(c, matrix[s][c]) for c in concepts if matrix[s][c] is not None]
            student_stats.append(
                StudentStats(
                    student_id=s,
                    n_concepts=len(present),
                    mean_mastery=round(statistics.fmean([v for _, v in present]), 4)
                    if present
                    else None,
                    mastered_count=sum(
                        1 for _, v in present if v >= cfg.mastered_threshold
                    ),
                    at_risk_count=sum(
                        1 for _, v in present if v < cfg.learning_threshold
                    ),
                    weakest_concepts=sorted(present, key=lambda kv: kv[1])[
                        :weakest_per_student
                    ],
                )
            )

        priority = [
            c.concept_id
            for c in sorted(
                (c for c in concept_stats if c.n_students > 0),
                key=lambda c: (
                    -c.reteach_priority,
                    c.mean if c.mean is not None else 1.0,
                    c.concept_id,
                ),
            )
        ]
        all_vals = [v for row in matrix.values() for v in row.values() if v is not None]
        cohort = {
            "n_students": len(students),
            "n_concepts": len(concepts),
            "n_cells": len(students) * len(concepts),
            "n_filled_cells": len(all_vals),
            "fill_rate": round(len(all_vals) / (len(students) * len(concepts)), 4)
            if students and concepts
            else 0.0,
            "overall_mean_mastery": round(statistics.fmean(all_vals), 4)
            if all_vals
            else None,
            "students_at_risk": sum(1 for s in student_stats if s.at_risk_count > 0),
            "critical_concepts": [
                c.concept_id for c in concept_stats if c.status == "CRITICAL"
            ],
        }
        return HeatmapReport(
            students,
            concepts,
            labels,
            matrix,
            concept_stats,
            student_stats,
            priority,
            alerts,
            cohort,
        )


def aggregate_heatmap(
    records: Iterable[Any], config: HeatmapConfig | None = None, **kwargs: Any
) -> HeatmapReport:
    """Convenience wrapper around :class:`TeacherHeatmapAggregator`."""
    return TeacherHeatmapAggregator(config).aggregate(records, **kwargs)


def records_from_state_store_json(data: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Adapt a persisted ``StudentStateStore`` JSON dump to input records.

    That file is ``{"student_id::concept_id": {StudentConceptMastery...}}``.
    """
    records = []
    for key, val in data.items():
        if not isinstance(val, Mapping):
            raise ValueError(  # noqa: TRY004 -- ValueError is the tested public contract
                f"state-store entry {key!r} is not an object"
            )
        rec = dict(val)
        if "student_id" not in rec or "concept_id" not in rec:
            parts = str(key).split("::", 1)
            if len(parts) != 2:
                raise ValueError(f"cannot derive student/concept from key {key!r}")
            rec.setdefault("student_id", parts[0])
            rec.setdefault("concept_id", parts[1])
        records.append(rec)
    return records


def records_from_csv_text(text: str) -> list[dict[str, Any]]:
    """Parse CSV with student_id, concept_id and a mastery column.

    Accepts ``bkt_p_mastery`` / ``p_mastery`` / ``mastery``; an optional
    ``diagnosed_misconceptions`` column is split on ``;``.
    """
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("CSV has no header row")
    mastery_col = next((c for c in _MASTERY_FIELDS if c in reader.fieldnames), None)
    if (
        mastery_col is None
        or "student_id" not in reader.fieldnames
        or "concept_id" not in reader.fieldnames
    ):
        raise ValueError(
            "CSV needs student_id, concept_id and one of " + "/".join(_MASTERY_FIELDS)
        )
    records = []
    for row in reader:
        if not (row.get("student_id") or "").strip():
            continue
        try:
            p = float(row[mastery_col])
        except (TypeError, ValueError):
            raise ValueError(f"non-numeric mastery in row {row!r}") from None
        misc = [
            m.strip()
            for m in (row.get("diagnosed_misconceptions") or "").split(";")
            if m.strip()
        ]
        records.append(
            {
                "student_id": row["student_id"].strip(),
                "concept_id": row["concept_id"].strip(),
                "bkt_p_mastery": p,
                "diagnosed_misconceptions": misc,
            }
        )
    return records


def synthetic_cohort(n_students: int = 12, seed: int = 42) -> list[dict[str, Any]]:
    """Deterministic SYNTHETIC demo data (not real students) for the UI demo.

    One concept is deliberately weak and one polarised so every alert type
    is visible in the demo.
    """
    rng = random.Random(seed)
    concepts = [
        ("limits", 0.78),
        ("derivatives", 0.62),
        ("chain_rule", 0.34),
        ("integrals", 0.55),
        ("series", None),
    ]  # series: polarised
    records = []
    for i in range(1, n_students + 1):
        ability = rng.gauss(0, 0.12)
        for cid, centre in concepts:
            if rng.random() < 0.08:  # missing cell, as in real data
                continue
            if centre is None:
                p = rng.gauss(0.97 if i % 2 else 0.18, 0.05)
            else:
                p = rng.gauss(centre + ability, 0.13)
            p = round(max(0.01, min(0.99, p)), 4)
            misc = (
                ["sign_error"]
                if cid == "chain_rule" and p < 0.5 and rng.random() < 0.7
                else []
            )
            records.append(
                {
                    "student_id": f"S{i:02d}",
                    "concept_id": cid,
                    "bkt_p_mastery": p,
                    "diagnosed_misconceptions": misc,
                }
            )
    return records
