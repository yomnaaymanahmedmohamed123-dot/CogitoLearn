"""Tests for Feature 2: TextMisconceptionDetector."""

import pytest
from _bootstrap import ensure_service4_on_path

ensure_service4_on_path()

from misconception_analyzer.advanced_diagnoser import AdvancedErrorDiagnoser
from text_misconception_detector import (
    TextMisconceptionDetector,
    normalize_text,
)


@pytest.fixture
def detector():
    return TextMisconceptionDetector()


def test_lexicon_covers_entire_pattern_library(detector):
    # Every pattern the project knows must be detectable from text, and
    # the detector must not invent ids the library does not have.
    assert detector.covered_pattern_ids() == detector.library_pattern_ids()
    assert len(detector.covered_pattern_ids()) == 14


def test_detects_arabic_invariance_and_superficial(detector):
    hits = detector.detect(
        "أرى أن الناتج ثابت دائمًا، فهو مجرد إجراء شكلي لا يؤثر على الأداء."
    )
    ids = {h.misconception_id for h in hits}
    assert "MISC_INVARIANCE_FALLACY" in ids
    assert "MISC_SUPERFICIAL_REDUCTION" in ids
    for h in hits:
        assert 0.0 < h.confidence <= 0.95
        assert h.risk_score == pytest.approx(h.confidence * h.severity, abs=1e-3)
        assert h.matched_cues and h.evidence_snippets
        assert h.remediation_action_ar  # joined from the pattern library


def test_arabic_normalisation_variants_match(detector):
    # Diacritics, ة/ه and إ/ا variants of the same claim must still match.
    # ئ->ي as well, so دائمًا normalises to دايما on both cue and text side.
    assert normalize_text("النَّاتِجُ ثَابِتٌ دَائِمًا") == "الناتج ثابت دايما"
    hits = detector.detect("الناتج ثابت دائما مهما حدث")
    assert hits and hits[0].misconception_id == "MISC_INVARIANCE_FALLACY"


def test_negation_guard_refutation_is_not_a_hit(detector):
    hits = detector.detect(
        "ليس صحيحًا أن الناتج ثابت دائمًا؛ بل يتغير بتغير المدخلات والسياق."
    )
    assert all(h.misconception_id != "MISC_INVARIANCE_FALLACY" for h in hits)
    hits_en = detector.detect(
        "It is false that the output is always the same; it depends on inputs."
    )
    assert all(h.misconception_id != "MISC_INVARIANCE_FALLACY" for h in hits_en)


def test_english_cues_detected(detector):
    hits = detector.detect(
        "The model is completely random, just pure chance, "
        "and the two concepts are identical."
    )
    ids = {h.misconception_id for h in hits}
    assert "MISC_STOCHASTIC_CONFUSION" in ids
    assert "MISC_CONFLATION" in ids


def test_corroborating_cues_raise_confidence(detector):
    one = detector.detect("النموذج عشوائي بالكامل.")
    two = detector.detect("النموذج عشوائي بالكامل، مجرد صدفة لا أكثر.")
    conf_one = next(
        h.confidence for h in one if h.misconception_id == "MISC_STOCHASTIC_CONFUSION"
    )
    conf_two = next(
        h.confidence for h in two if h.misconception_id == "MISC_STOCHASTIC_CONFUSION"
    )
    assert conf_two > conf_one


def test_clean_and_empty_text_yield_no_hits(detector):
    assert detector.detect("") == []
    assert (
        detector.detect(
            "تعتمد آلية الانتباه على أوزان محسوبة من الاستعلامات والمفاتيح، "
            "وتتغير النتيجة بتغير المدخلات والسياق."
        )
        == []
    )


def test_hits_sorted_by_risk_descending(detector):
    hits = detector.detect("العكس صحيح دائمًا، والمصطلحان مترادفان، وهو مجرد صدفة.")
    risks = [h.risk_score for h in hits]
    assert risks == sorted(risks, reverse=True)
    assert len(hits) >= 3


def test_record_into_existing_diagnoser(detector):
    diagnoser = AdvancedErrorDiagnoser()
    hits = detector.detect("الناتج ثابت دائمًا ولا يتغير مهما تغيرت المدخلات.")
    recorded = detector.record_into(diagnoser, "s1", "c_attention", hits)
    assert recorded == len(hits) >= 1
    diagnoses = diagnoser.diagnose_student("s1")
    assert diagnoses[0].misconception_id == "MISC_INVARIANCE_FALLACY"
    assert diagnoses[0].occurrences == 1
    assert diagnoses[0].confidence > 0.0
    # Repeated text evidence accumulates like repeated MCQ errors.
    detector.record_into(diagnoser, "s1", "c_attention", hits)
    detector.record_into(diagnoser, "s1", "c_attention", hits)
    diagnoses = diagnoser.diagnose_student("s1")
    assert diagnoses[0].occurrences == 3
    assert diagnoses[0].is_persistent is True


def test_batch_detection(detector):
    results = detector.detect_batch(
        [
            "احفظ الخطوات فقط ولا حاجة لفهم السبب.",
            "شرح سليم تماما للمفهوم وخطواته.",
        ]
    )
    assert (
        results[0]
        and results[0][0].misconception_id == "MISC_PROCEDURE_WITHOUT_CONCEPT"
    )
    assert results[1] == []


def test_invalid_min_confidence_raises():
    with pytest.raises(ValueError):
        TextMisconceptionDetector(min_confidence=1.5)
