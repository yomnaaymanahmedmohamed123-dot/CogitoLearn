"""Classical item analysis for a whole administered test (add11).

What this adds over Service 4's existing
``bloom_engine/item_analysis.py`` (single item, uncorrected point-biserial
against a caller-supplied total, distractor *rates* only):

* input is the full response matrix (students x items), so totals, rest
  scores and reliability are derived consistently in one place;
* **corrected** point-biserial: item vs. rest-of-test score (the item is
  removed from its own criterion, so short tests are not inflated);
* Kelley's upper/lower-27% discrimination index ``D``;
* test reliability: Cronbach's alpha, KR-20 (dichotomous tests),
  alpha-if-item-deleted and the standard error of measurement (SEM);
* distractor functioning with teeth: each option gets its own
  point-biserial against the rest score, so a wrong option that attracts
  *strong* students (``KEY_SUSPECT``) is caught, not just dead options;
* partial credit (``max_scores``) and missing responses (``None``);
* IRT seed parameters (a, b) so a classically-screened bank can warm-start
  Service 4's 2PL calibrator instead of starting from a=1, b=0.

Pure standard library, deterministic, no I/O.  Threshold defaults mirror
Service 4 ``config.py`` (ideal p in [0.30, 0.80], discrimination good
>= 0.30, poor < 0.10) so verdicts agree with the existing engine.

Conventions (stated because they change the numbers):
* variances / SD are population (divide by n); alpha is a ratio, so the
  choice cancels as long as it is consistent;
* alpha / KR-20 / alpha-if-deleted use complete cases only (students who
  answered every item); per-item statistics use every observed response;
* upper/lower groups are formed on the total score, size
  ``max(1, round(0.27 * n))`` capped at ``n // 2``, ties broken by row
  order (deterministic).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

Score = float | None  # None = missing / not administered


@dataclass(frozen=True)
class ItemAnalysisConfig:
    """Thresholds; defaults aligned with Service 4 ``config.py``."""

    difficulty_ideal_min: float = 0.30
    difficulty_ideal_max: float = 0.80
    difficulty_very_hard: float = 0.10
    difficulty_very_easy: float = 0.95
    discrimination_good: float = 0.30
    discrimination_poor: float = 0.10
    upper_lower_fraction: float = 0.27
    upper_lower_low: float = 0.20
    non_functioning_rate: float = 0.05
    min_n_for_verdict: int = 10
    small_sample_n: int = 30
    alpha_gain_flag: float = 0.02


@dataclass
class OptionStats:
    """Per-option statistics: chooser rate and point-biserial vs rest score."""

    option_id: str
    is_key: bool
    n_chosen: int
    rate: float  # share of respondents choosing it
    mean_rest_score: float | None  # mean rest score of its choosers
    point_biserial: float  # chosen(1/0) vs rest score
    functioning: bool  # key: always True; else rate >= 5%


@dataclass
class ItemStats:
    """Per-item statistics: difficulty, discrimination, verdict and flags."""

    item_id: str
    n: int  # observed responses
    n_missing: int
    max_score: float
    difficulty: float  # p = mean / max_score, in [0, 1]
    difficulty_label: str  # very_hard|hard|ideal|easy|very_easy
    corrected_point_biserial: float  # item vs rest-of-test
    upper_lower_d: float | None  # Kelley D, in [-1, 1]
    variance: float  # population variance of item scores
    alpha_if_deleted: float | None
    verdict: str  # RETAIN|REVISE|DISCARD|INSUFFICIENT_DATA
    flags: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)  # Arabic, teacher-facing
    options: list[OptionStats] = field(default_factory=list)


@dataclass
class TestAnalysis:
    """Whole-test summary: totals, reliability, per-item stats."""

    n_students: int
    n_items: int
    n_complete_cases: int
    mean_total: float
    sd_total: float
    median_total: float
    min_total: float
    max_total: float
    cronbach_alpha: float | None
    kr20: float | None  # only for dichotomous 0/1 tests
    sem: float | None  # sd * sqrt(1 - alpha)
    items: list[ItemStats] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def verdict_counts(self) -> dict[str, int]:
        """How many items received each verdict."""
        counts: dict[str, int] = {}
        for it in self.items:
            counts[it.verdict] = counts.get(it.verdict, 0) + 1
        return counts

    def flagged_items(self) -> list[ItemStats]:
        """Items needing action (anything not RETAIN), worst first."""
        order = {"DISCARD": 0, "REVISE": 1, "INSUFFICIENT_DATA": 2}
        bad = [it for it in self.items if it.verdict != "RETAIN"]
        return sorted(
            bad, key=lambda it: (order.get(it.verdict, 3), it.corrected_point_biserial)
        )

    def to_dict(self) -> dict:
        """Dict form, with verdict_counts added for convenience."""
        data = asdict(self)
        data["verdict_counts"] = self.verdict_counts
        return data


# --------------------------------------------------------------------------
# Core entry points
# --------------------------------------------------------------------------


def analyze_responses(
    scores: Sequence[Sequence[Score]],
    item_ids: Sequence[str] | None = None,
    max_scores: Sequence[float] | None = None,
    config: ItemAnalysisConfig | None = None,
) -> TestAnalysis:
    """Analyse a students x items score matrix.

    ``scores[i][j]`` is student *i*'s score on item *j* in
    ``[0, max_scores[j]]`` (default max 1.0, i.e. dichotomous), or
    ``None`` when missing/not administered.
    """
    cfg = config or ItemAnalysisConfig()
    matrix, ids, maxs = _validate_matrix(scores, item_ids, max_scores)
    return _analyze(
        matrix, ids, maxs, cfg, choices=None, answer_key=None, option_ids=None
    )


def analyze_choices(
    choices: Sequence[Sequence[str | None]],
    answer_key: Sequence[str],
    item_ids: Sequence[str] | None = None,
    option_ids: Sequence[Sequence[str]] | None = None,
    config: ItemAnalysisConfig | None = None,
) -> TestAnalysis:
    """Analyse MCQ choices: ``choices[i][j]`` = option student *i* picked
    on item *j* (``None`` = blank).  Adds per-option distractor stats."""
    cfg = config or ItemAnalysisConfig()
    if not choices:
        raise ValueError("choices must contain at least one student row")
    n_items = len(answer_key)
    if n_items == 0:
        raise ValueError("answer_key must contain at least one item")
    for row in choices:
        if len(row) != n_items:
            raise ValueError("every choices row must match len(answer_key)")
    ids = (
        list(item_ids)
        if item_ids is not None
        else [f"item_{j + 1}" for j in range(n_items)]
    )
    if len(ids) != n_items:
        raise ValueError("item_ids must match len(answer_key)")
    if option_ids is not None and len(option_ids) != n_items:
        raise ValueError("option_ids must match len(answer_key)")

    scores: list[list[Score]] = [
        [
            None if c is None else (1.0 if c == answer_key[j] else 0.0)
            for j, c in enumerate(row)
        ]
        for row in choices
    ]
    return _analyze(
        scores,
        ids,
        [1.0] * n_items,
        cfg,
        choices=choices,
        answer_key=list(answer_key),
        option_ids=option_ids,
    )


def seed_irt_parameters(item: ItemStats) -> dict[str, float]:
    """Warm-start 2PL (a, b) from classical statistics.

    ``b = ln((1-p)/p)`` (difficulty on the logit scale, so an easy item
    gets a negative b) and ``a = 1.702 * r / sqrt(1-r^2)`` from the
    corrected point-biserial.  Clipped to Service 4's calibration bounds
    a in [0.1, 3], b in [-4, 4].  This is a *seed* for
    ``irt_engine.ItemCalibrator``, not a calibration.
    """
    p = min(max(item.difficulty, 0.01), 0.99)
    b = math.log((1.0 - p) / p)
    r = item.corrected_point_biserial
    if r <= 0:
        a = 0.1
    else:
        r = min(r, 0.95)
        a = 1.702 * r / math.sqrt(1.0 - r * r)
    return {
        "discrimination_a": round(min(max(a, 0.1), 3.0), 4),
        "difficulty_b": round(min(max(b, -4.0), 4.0), 4),
    }


# --------------------------------------------------------------------------
# Internals
# --------------------------------------------------------------------------


def _validate_matrix(scores, item_ids, max_scores):
    if not scores:
        raise ValueError("scores must contain at least one student row")
    n_items = len(scores[0])
    if n_items == 0:
        raise ValueError("scores rows must contain at least one item")
    ids = (
        list(item_ids)
        if item_ids is not None
        else [f"item_{j + 1}" for j in range(n_items)]
    )
    maxs = [float(m) for m in max_scores] if max_scores is not None else [1.0] * n_items
    if len(ids) != n_items or len(maxs) != n_items:
        raise ValueError("item_ids / max_scores must match the item count")
    if len(set(ids)) != n_items:
        raise ValueError("item_ids must be unique")
    if any(m <= 0 for m in maxs):
        raise ValueError("max_scores must be positive")

    matrix: list[list[Score]] = []
    for row in scores:
        if len(row) != n_items:
            raise ValueError("scores matrix is ragged")
        clean: list[Score] = []
        for j, value in enumerate(row):
            if value is None:
                clean.append(None)
                continue
            if isinstance(value, bool):
                value = float(value)
            if not isinstance(value, (int, float)) or math.isnan(value):
                raise ValueError(f"non-numeric score: {value!r}")
            if not 0.0 <= value <= maxs[j]:
                raise ValueError(f"score {value} outside [0, {maxs[j]}] for {ids[j]}")
            clean.append(float(value))
        matrix.append(clean)
    return matrix, ids, maxs


def _analyze(matrix, ids, maxs, cfg, choices, answer_key, option_ids):
    n_students, n_items = len(matrix), len(ids)
    totals = [sum(v for v in row if v is not None) for row in matrix]
    complete = [row for row in matrix if all(v is not None for v in row)]

    alpha = _cronbach_alpha(complete)
    kr20 = _kr20(complete, maxs)
    sd_total = _sd(totals)
    sem = (
        sd_total * math.sqrt(1.0 - alpha)
        if alpha is not None and alpha <= 1.0
        else None
    )

    warnings: list[str] = []
    if n_students < cfg.small_sample_n:
        warnings.append(
            f"عيّنة صغيرة ({n_students} طالبًا): مؤشرات الصعوبة والتمييز "
            "غير مستقرة، وتُقرأ كإشارة أولية لا كحكم نهائي."
        )
    if n_items == 1:
        warnings.append("اختبار من بند واحد: لا ثبات (ألفا) ولا تمييز مصحّح.")
    if len(complete) < n_students:
        warnings.append(
            f"الثبات حُسب على {len(complete)} حالة مكتملة من أصل "
            f"{n_students} (إجابات مفقودة مستبعدة)."
        )

    items = [
        _analyze_item(
            j,
            matrix,
            totals,
            ids[j],
            maxs[j],
            cfg,
            alpha,
            complete,
            choices,
            answer_key,
            option_ids,
        )
        for j in range(n_items)
    ]
    ordered = sorted(totals)
    median = (
        ordered[n_students // 2]
        if n_students % 2
        else (ordered[n_students // 2 - 1] + ordered[n_students // 2]) / 2
    )
    return TestAnalysis(
        n_students=n_students,
        n_items=n_items,
        n_complete_cases=len(complete),
        mean_total=round(_mean(totals), 4),
        sd_total=round(sd_total, 4),
        median_total=round(median, 4),
        min_total=min(totals),
        max_total=max(totals),
        cronbach_alpha=None if alpha is None else round(alpha, 4),
        kr20=None if kr20 is None else round(kr20, 4),
        sem=None if sem is None else round(sem, 4),
        items=items,
        warnings=warnings,
    )


def _analyze_item(
    j,
    matrix,
    totals,
    item_id,
    max_score,
    cfg,
    alpha,
    complete,
    choices,
    answer_key,
    option_ids,
) -> ItemStats:
    pairs = [
        (row[j], totals[i] - row[j])  # (item, rest) observed
        for i, row in enumerate(matrix)
        if row[j] is not None
    ]
    n = len(pairs)
    n_missing = len(matrix) - n
    if n == 0:
        return ItemStats(
            item_id,
            0,
            n_missing,
            max_score,
            0.0,
            "very_hard",
            0.0,
            None,
            0.0,
            None,
            "INSUFFICIENT_DATA",
            ["NO_RESPONSES"],
            ["لا توجد إجابات على هذا البند."],
        )

    item_scores = [p[0] for p in pairs]
    rest_scores = [p[1] for p in pairs]
    difficulty = _mean(item_scores) / max_score
    variance = _variance(item_scores)
    r_rest = _pearson(item_scores, rest_scores)
    d_index = _upper_lower_d(matrix, totals, j, max_score, cfg)
    alpha_del = _alpha_if_deleted(complete, j)

    options: list[OptionStats] = []
    if choices is not None:
        options = _option_stats(
            j,
            choices,
            matrix,
            totals,
            answer_key[j],
            option_ids[j] if option_ids else None,
            cfg,
        )

    flags, reasons = _flags(
        cfg, n, difficulty, r_rest, d_index, variance, alpha, alpha_del, options
    )
    verdict = _verdict(cfg, n, r_rest, flags)
    return ItemStats(
        item_id=item_id,
        n=n,
        n_missing=n_missing,
        max_score=max_score,
        difficulty=round(difficulty, 4),
        difficulty_label=_difficulty_label(difficulty, cfg),
        corrected_point_biserial=round(r_rest, 4),
        upper_lower_d=None if d_index is None else round(d_index, 4),
        variance=round(variance, 4),
        alpha_if_deleted=None if alpha_del is None else round(alpha_del, 4),
        verdict=verdict,
        flags=flags,
        reasons=reasons,
        options=options,
    )


def _flags(cfg, n, p, r, d, variance, alpha, alpha_del, options):
    flags: list[str] = []
    reasons: list[str] = []

    def flag_item(flag: str, reason: str) -> None:
        """Record one quality flag with its Arabic explanation."""
        flags.append(flag)
        reasons.append(reason)

    if variance == 0:
        flag_item("NO_VARIANCE", "كل الطلاب حصلوا على نفس الدرجة؛ البند لا يميّز أحدًا.")
    if p > cfg.difficulty_very_easy:
        flag_item("VERY_EASY", f"سهل جدًا (p={p:.2f}): يجتازه الجميع تقريبًا.")
    elif p > cfg.difficulty_ideal_max:
        flag_item("TOO_EASY", f"أسهل من النطاق المثالي (p={p:.2f} > 0.80).")
    if p < cfg.difficulty_very_hard:
        flag_item("VERY_HARD", f"صعب جدًا (p={p:.2f}): راجع صحة المفتاح وتدريس المحتوى.")
    elif p < cfg.difficulty_ideal_min:
        flag_item("TOO_HARD", f"أصعب من النطاق المثالي (p={p:.2f} < 0.30).")

    if r < 0:
        flag_item(
            "NEGATIVE_DISCRIMINATION",
            f"تمييز سالب (r={r:.2f}): الأقوياء يخطئون فيه أكثر من الضعفاء؛ "
            "غالبًا خطأ في مفتاح الإجابة.",
        )
    elif r < cfg.discrimination_poor:
        flag_item("POOR_DISCRIMINATION", f"تمييز ضعيف (r={r:.2f} < 0.10).")
    elif r < cfg.discrimination_good:
        flag_item("MARGINAL_DISCRIMINATION", f"تمييز حدّي (r={r:.2f} < 0.30).")

    if d is not None and d < cfg.upper_lower_low and r >= 0:
        flag_item(
            "LOW_UPPER_LOWER_D",
            f"فرق المجموعتين العليا والدنيا صغير (D={d:.2f} < 0.20).",
        )
    if (
        alpha is not None
        and alpha_del is not None
        and alpha_del > alpha + cfg.alpha_gain_flag
    ):
        flag_item(
            "ALPHA_IMPROVES_WITHOUT_ITEM",
            f"حذف البند يرفع ثبات الاختبار ({alpha:.2f} ← {alpha_del:.2f}).",
        )
    if n < cfg.small_sample_n:
        flag_item("SMALL_SAMPLE", f"عدد المجيبين صغير ({n})؛ المؤشرات غير مستقرة.")

    dead = [o.option_id for o in options if not o.is_key and not o.functioning]
    if dead:
        flag_item(
            "NON_FUNCTIONING_DISTRACTOR",
            f"مشتتات لا يختارها أحد تقريبًا (<5%): {', '.join(dead)}.",
        )
    key = next((o for o in options if o.is_key), None)
    for o in options:
        if o.is_key:
            continue
        if (
            key is not None
            and o.point_biserial > key.point_biserial
            and o.point_biserial > 0
        ):
            flag_item(
                "KEY_SUSPECT",
                f"المشتت {o.option_id} يجذب الأقوياء أكثر من المفتاح نفسه؛ "
                "تحقق من مفتاح الإجابة أو من غموض الصياغة.",
            )
        elif o.point_biserial > 0.10:
            flag_item(
                "DISTRACTOR_ATTRACTS_STRONG",
                f"المشتت {o.option_id} يجذب الطلاب الأقوياء (r={o.point_biserial:.2f}).",
            )
    return flags, reasons


def _verdict(cfg, n, r, flags) -> str:
    if n < cfg.min_n_for_verdict:
        return "INSUFFICIENT_DATA"
    if r < 0 or "KEY_SUSPECT" in flags:
        return "DISCARD"
    blocking = {
        "NO_VARIANCE",
        "VERY_EASY",
        "VERY_HARD",
        "TOO_EASY",
        "TOO_HARD",
        "POOR_DISCRIMINATION",
        "MARGINAL_DISCRIMINATION",
        "LOW_UPPER_LOWER_D",
        "NON_FUNCTIONING_DISTRACTOR",
        "DISTRACTOR_ATTRACTS_STRONG",
        "ALPHA_IMPROVES_WITHOUT_ITEM",
    }
    return "REVISE" if blocking & set(flags) else "RETAIN"


def _option_stats(j, choices, matrix, totals, key, declared, cfg):
    respondents = [i for i, row in enumerate(choices) if row[j] is not None]
    n = len(respondents)
    seen = {choices[i][j] for i in respondents}
    option_ids = list(declared) if declared else sorted(seen | {key})
    rest = {i: totals[i] - matrix[i][j] for i in respondents}
    stats = []
    for oid in option_ids:
        choosers = [i for i in respondents if choices[i][j] == oid]
        rate = len(choosers) / n if n else 0.0
        indicator = [1.0 if choices[i][j] == oid else 0.0 for i in respondents]
        stats.append(
            OptionStats(
                option_id=oid,
                is_key=(oid == key),
                n_chosen=len(choosers),
                rate=round(rate, 4),
                mean_rest_score=round(_mean([rest[i] for i in choosers]), 4)
                if choosers
                else None,
                point_biserial=round(
                    _pearson(indicator, [rest[i] for i in respondents]), 4
                ),
                functioning=(oid == key) or rate >= cfg.non_functioning_rate,
            )
        )
    return stats


def _upper_lower_d(matrix, totals, j, max_score, cfg) -> float | None:
    observed = [i for i, row in enumerate(matrix) if row[j] is not None]
    n = len(observed)
    if n < 4:
        return None
    k = min(max(1, round(cfg.upper_lower_fraction * n)), n // 2)
    ranked = sorted(observed, key=lambda i: (-totals[i], i))
    upper = [matrix[i][j] for i in ranked[:k]]
    lower = [matrix[i][j] for i in ranked[-k:]]
    return (_mean(upper) - _mean(lower)) / max_score


def _cronbach_alpha(complete: list[list[float]]) -> float | None:
    if len(complete) < 2 or len(complete[0]) < 2:
        return None
    k = len(complete[0])
    item_var_sum = sum(_variance([row[j] for row in complete]) for j in range(k))
    total_var = _variance([sum(row) for row in complete])
    if total_var == 0:
        return None
    return k / (k - 1) * (1.0 - item_var_sum / total_var)


def _kr20(complete, maxs) -> float | None:
    if len(complete) < 2 or len(maxs) < 2 or any(m != 1.0 for m in maxs):
        return None
    if any(v not in (0.0, 1.0) for row in complete for v in row):
        return None
    k = len(maxs)
    pq_sum = 0.0
    for j in range(k):
        p = _mean([row[j] for row in complete])
        pq_sum += p * (1.0 - p)
    total_var = _variance([sum(row) for row in complete])
    if total_var == 0:
        return None
    return k / (k - 1) * (1.0 - pq_sum / total_var)


def _alpha_if_deleted(complete, j) -> float | None:
    if len(complete) < 2 or len(complete[0]) < 3:
        return None
    reduced = [[v for c, v in enumerate(row) if c != j] for row in complete]
    return _cronbach_alpha(reduced)


def _difficulty_label(p: float, cfg) -> str:
    if p < cfg.difficulty_very_hard:
        return "very_hard"
    if p < cfg.difficulty_ideal_min:
        return "hard"
    if p <= cfg.difficulty_ideal_max:
        return "ideal"
    if p <= cfg.difficulty_very_easy:
        return "easy"
    return "very_easy"


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _variance(xs: Sequence[float]) -> float:
    if not xs:
        return 0.0
    m = _mean(xs)
    return sum((x - m) ** 2 for x in xs) / len(xs)


def _sd(xs: Sequence[float]) -> float:
    return math.sqrt(_variance(xs))


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 3:
        return 0.0
    mx, my = _mean(xs), _mean(ys)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / n
    denom = _sd(xs) * _sd(ys)
    return cov / denom if denom else 0.0
