"""
Feature 2 — Free-text misconception detector (Arabic + English).
=================================================================
What the original Service 4 already does: misconceptions are only ever
recorded when a student picks a tagged MCQ distractor
(``PedagogyCoordinator.process_mcq_response`` ->
``AdvancedErrorDiagnoser.record_error``).  A misconception expressed in a
free-text / essay answer is invisible to the diagnoser.

What this feature adds (new logic, same pattern library):

* **Cue-lexicon scanning** of free text against every pattern in the
  existing ``misconception_analyzer.pattern_library.PATTERN_LIBRARY``
  (all 14 patterns), with Arabic-aware normalisation (diacritics and
  tatweel stripped; إ/أ/آ→ا, ى→ي, ة→ه, ؤ→و, ئ→ي) so spelling variants of
  the same claim still match, plus English cues for mixed-language answers.
* **Negation guard** — a cue preceded by a denial frame («ليس صحيحًا أن…»,
  "it is false that…") is *not* counted: refuting a misconception is
  evidence of understanding, not of holding it.
* **Confidence + risk scoring** joined with the pattern library's
  severity/remediation fields, in the same shape the advanced diagnoser
  uses (``risk = confidence * severity``).
* **Direct integration**: ``record_into`` feeds hits into the existing
  ``AdvancedErrorDiagnoser`` via its public ``record_error`` API, after
  which ``diagnose_student`` / the unified report see text-derived
  diagnoses alongside MCQ-derived ones, unchanged.

This is a deterministic, offline, explainable detector: every hit carries
the exact cues matched and the surrounding evidence snippet.  It is a
first-pass triage signal (like the rule-based MCQ generator), not a
replacement for an LLM judge where one is available.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Sequence

from _bootstrap import ensure_service4_on_path
from pydantic import BaseModel, Field

ensure_service4_on_path()

from misconception_analyzer.pattern_library import (
    PATTERN_LIBRARY,
    get_pattern,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Arabic-aware normalisation
# ---------------------------------------------------------------------------
_DIACRITICS = re.compile(r"[\u064b-\u0652\u0670\u0640]")  # harakat + tatweel
_CHAR_MAP = str.maketrans(
    {
        "إ": "ا",
        "أ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ة": "ه",
        "ؤ": "و",
        "ئ": "ي",
    }
)
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_text(text: str) -> str:
    """Normalise Arabic/English text for cue matching (idempotent)."""
    text = _DIACRITICS.sub("", text or "")
    text = text.translate(_CHAR_MAP)
    text = _PUNCT.sub(" ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


# Denial frames: a cue right after one of these is being refuted, not held.
_NEGATION_FRAMES = [
    "ليس صحيحا ان",
    "غير صحيح ان",
    "لا يصح القول",
    "من الخطا القول",
    "ليس من الصحيح ان",
    "خطا ان نقول",
    "not true that",
    "it is false that",
    "isnt true",
    "wrong to say",
]
_NEGATION_WINDOW_CHARS = 48

# ---------------------------------------------------------------------------
# Cue lexicon: pattern_id -> [(cue phrase, weight 0..1), ...]
# Phrases are written naturally and normalised with the same function as
# the student text before matching.  Every id here exists in
# PATTERN_LIBRARY (asserted in the tests).
# ---------------------------------------------------------------------------
CUE_LEXICON: dict[str, list[tuple[str, float]]] = {
    "MISC_INVERSE_LOGIC": [
        ("العكس صحيح دائما", 0.9),
        ("يكفي تحقق النتيجة لضمان الشرط", 0.85),
        ("the converse is always true", 0.9),
        ("if the result happens the condition must hold", 0.8),
    ],
    "MISC_CAUSE_EFFECT_SWAP": [
        ("النتيجة هي سبب الظاهرة", 0.9),
        ("الأثر هو الذي يسبب", 0.85),
        ("المخرجات تسبب المدخلات", 0.85),
        ("the effect causes the cause", 0.9),
    ],
    "MISC_CONFLATION": [
        ("المفهومان متطابقان تماما", 0.9),
        ("هما نفس الشيء تماما", 0.8),
        ("لا فرق بينهما إطلاقا", 0.8),
        ("the two concepts are identical", 0.9),
    ],
    "MISC_TERMINOLOGY_CONFUSION": [
        ("المصطلحان مترادفان", 0.85),
        ("يستخدمان بالتبادل دون فرق", 0.8),
        ("the terms are synonyms", 0.85),
        ("interchangeable terms", 0.75),
    ],
    "MISC_OVERSIMPLIFICATION": [
        ("قاعدة واحدة تكفي دائما", 0.85),
        ("بدون أي استثناءات أو شروط", 0.8),
        ("one simple rule always works", 0.85),
        ("no exceptions ever", 0.7),
    ],
    "MISC_OVERGENERALIZATION": [
        ("من هذا المثال نستنتج أن الكل", 0.9),
        ("ينطبق على جميع الحالات", 0.75),
        ("applies to all cases", 0.75),
        ("every single case", 0.7),
    ],
    "MISC_EXAMPLE_AS_RULE": [
        ("هذا المثال هو التعريف نفسه", 0.9),
        ("المثال يمثل كل الحالات الممكنة", 0.85),
        ("the example is the definition", 0.9),
    ],
    "MISC_INVARIANCE_FALLACY": [
        ("الناتج ثابت دائما", 0.9),
        ("لا يتغير مهما تغيرت المدخلات", 0.9),
        ("نتائج متطابقة تماما مهما", 0.85),
        ("output is always the same", 0.9),
    ],
    "MISC_CONTEXT_NEGLECT": [
        ("تطبق في أي سياق", 0.85),
        ("بغض النظر عن الشروط", 0.8),
        ("regardless of the conditions", 0.8),
        ("in every context", 0.7),
    ],
    "MISC_STOCHASTIC_CONFUSION": [
        ("عشوائي بالكامل", 0.9),
        ("مجرد صدفة", 0.75),
        ("completely random", 0.9),
        ("pure chance", 0.8),
    ],
    "MISC_SUPERFICIAL_REDUCTION": [
        ("مجرد إجراء شكلي", 0.9),
        ("لا يؤثر على الأداء", 0.8),
        ("just a formality", 0.9),
        ("no real effect", 0.75),
    ],
    "MISC_PARTIAL_APPLICATION": [
        ("يكفي تنفيذ الخطوة الأولى", 0.9),
        ("باقي الخطوات غير مهمة", 0.85),
        ("only the first step matters", 0.9),
    ],
    "MISC_PROCEDURE_WITHOUT_CONCEPT": [
        ("احفظ الخطوات فقط", 0.85),
        ("لا حاجة لفهم السبب", 0.85),
        ("نطبق الخطوات دون فهم", 0.85),
        ("just memorize the steps", 0.85),
    ],
    "MISC_NEGATION_ERROR": [
        ("ليس كل يعني لا يوجد أي", 0.9),
        ("يبقى الرابط كما هو عند النفي", 0.9),
        ("not all means none", 0.9),
        ("negation keeps the same connector", 0.85),
    ],
}

# Pre-normalised lexicon + frames (normalising cues once, not per call).
_NORMALIZED_CUES: dict[str, list[tuple[str, float]]] = {
    pid: [(normalize_text(cue), w) for cue, w in cues]
    for pid, cues in CUE_LEXICON.items()
}
_NORMALIZED_FRAMES = [normalize_text(f) for f in _NEGATION_FRAMES]


class TextMisconceptionHit(BaseModel):
    """One misconception detected in free text, with its evidence."""

    misconception_id: str
    pattern_name_ar: str | None = None
    category: str | None = None
    confidence: float  # 0..1, from matched cue weights
    severity: float  # from the pattern library
    risk_score: float  # confidence * severity
    matched_cues: list[str] = Field(default_factory=list)
    evidence_snippets: list[str] = Field(default_factory=list)
    remediation_bloom_level: str | None = None
    remediation_action_ar: str | None = None


def _is_negated(normalized: str, match_start: int) -> bool:
    window = normalized[max(0, match_start - _NEGATION_WINDOW_CHARS) : match_start]
    return any(frame in window for frame in _NORMALIZED_FRAMES)


class TextMisconceptionDetector:
    """Scans free-text answers for known misconception patterns."""

    def __init__(self, min_confidence: float = 0.40) -> None:
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0, 1]")
        self.min_confidence = min_confidence

    @staticmethod
    def _confidence(total_weight: float) -> float:
        # Saturating curve: one strong cue ~0.6, corroborating cues -> ~0.95.
        return float(min(0.95, 1.0 - math.exp(-1.2 * total_weight)))

    def detect(self, text: str) -> list[TextMisconceptionHit]:
        """Return hits sorted by risk (highest first). Empty text -> []."""
        normalized = normalize_text(text)
        if not normalized:
            return []
        hits: list[TextMisconceptionHit] = []
        for pattern_id, cues in _NORMALIZED_CUES.items():
            matched: list[str] = []
            snippets: list[str] = []
            total_weight = 0.0
            for cue, weight in cues:
                start = normalized.find(cue)
                # A cue may occur several times; count it once, but skip
                # negated occurrences and keep looking for a held one.
                while start != -1 and _is_negated(normalized, start):
                    start = normalized.find(cue, start + 1)
                if start == -1:
                    continue
                matched.append(cue)
                total_weight += weight
                lo = max(0, start - 30)
                hi = min(len(normalized), start + len(cue) + 30)
                snippets.append(normalized[lo:hi].strip())
            if not matched:
                continue
            confidence = self._confidence(total_weight)
            if confidence < self.min_confidence:
                continue
            pattern = get_pattern(pattern_id)
            severity = pattern.severity if pattern else 0.5
            hits.append(
                TextMisconceptionHit(
                    misconception_id=pattern_id,
                    pattern_name_ar=pattern.name_ar if pattern else None,
                    category=pattern.category if pattern else None,
                    confidence=round(confidence, 4),
                    severity=severity,
                    risk_score=round(confidence * severity, 4),
                    matched_cues=matched,
                    evidence_snippets=snippets,
                    remediation_bloom_level=(
                        pattern.remediation_bloom_level if pattern else None
                    ),
                    remediation_action_ar=(
                        pattern.remediation_action_ar if pattern else None
                    ),
                )
            )
        hits.sort(key=lambda h: h.risk_score, reverse=True)
        return hits

    def detect_batch(self, texts: Sequence[str]) -> list[list[TextMisconceptionHit]]:
        """Detect misconceptions in each text, preserving order."""
        return [self.detect(t) for t in texts]

    def record_into(
        self,
        diagnoser,
        student_id: str,
        concept_id: str,
        hits: Sequence[TextMisconceptionHit],
    ) -> int:
        """Feed hits into the existing diagnoser (public API only).

        ``diagnoser`` is an ``AdvancedErrorDiagnoser`` (or the v1
        ``ErrorDiagnoser``); afterwards its ``diagnose_student`` /
        ``get_error_patterns`` include these text-derived errors.
        Returns how many hits were recorded.
        """
        for hit in hits:
            diagnoser.record_error(student_id, concept_id, hit.misconception_id)
        return len(hits)

    @staticmethod
    def covered_pattern_ids() -> list[str]:
        """Pattern ids this detector can recognise (subset check in tests)."""
        return sorted(CUE_LEXICON.keys())

    @staticmethod
    def library_pattern_ids() -> list[str]:
        """Ids of all patterns in the built-in misconception library."""
        return sorted(PATTERN_LIBRARY.keys())
