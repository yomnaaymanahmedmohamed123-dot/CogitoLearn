"""اختبارات Grounding Citation Checker — تشغيل: pytest -q (من هذا المجلد)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from citation_checker import (
    CheckerConfig,
    CitationChecker,
    Claim,
    EvidenceSpan,
    RejectReason,
    extract_numbers,
    normalize_text,
)

SPANS = [
    EvidenceSpan(
        "s1",
        "الانحدار الخطي يتنبأ بقيمة مستمرة باستخدام معادلة خطية",
        lecture_id="lec-1",
    ),
    EvidenceSpan(
        "s2",
        "Gradient descent updates weights with learning rate 0.01 for 100 epochs.",
        lecture_id="lec-1",
    ),
    EvidenceSpan(
        "s3", "الشبكات العصبية تتكون من طبقات متصلة بالكامل", lecture_id="lec-2"
    ),
    EvidenceSpan("s-empty", "   ", lecture_id="lec-1"),
    EvidenceSpan(
        "s-sum",
        "ملخص المحاضرة عن الانحدار الخطي والتدرج",
        lecture_id="lec-1",
        hierarchy_level=2,
    ),
]


def checker(**cfg):
    return CitationChecker(SPANS, CheckerConfig(**cfg))


# --- القبول الأساسي -------------------------------------------------------


def test_supported_claim_accepted():
    r = checker().check_claims([Claim("الانحدار الخطي يتنبأ بقيمة مستمرة", ("s1",))])
    assert r.accepted and r.faithfulness_score == 1.0
    assert r.status() == "VERIFIED"


def test_dict_inputs_like_contracts_accepted():
    """مدخلات بنفس شكل common/contracts.py (dict) بدون استيراد الأصل."""
    c = CitationChecker(
        [
            {
                "span_id": "x",
                "lecture_id": "l",
                "content_text": "Entropy measures uncertainty",
            }
        ]
    )
    r = c.check_claims(
        [
            {
                "claim_id": "c1",
                "statement": "Entropy measures uncertainty",
                "cited_span_ids": ["x"],
            }
        ]
    )
    assert r.accepted


def test_arabic_normalization_diacritics_and_alef():
    c = CitationChecker([EvidenceSpan("a", "الإِنْتْرُوبيا مقياس عدم اليقين")])
    r = c.check_claims([Claim("الانتروبيا مقياس عدم اليقين", ("a",))])
    assert r.accepted


def test_arabic_indic_digits_match_western():
    assert extract_numbers("المعدل ٠٫٠١ و ١٠٠ دورة") == ["0.01", "100"]
    r = checker().check_claims(
        [Claim("Gradient descent uses learning rate ٠٫٠١", ("s2",))]
    )
    assert RejectReason.NUMBER_NOT_IN_EVIDENCE not in r.verdicts[0].reasons


# --- الرفض البنيوي --------------------------------------------------------


def test_claim_without_citation_rejected():
    r = checker().check_claims([Claim("الانحدار الخطي مفيد", ())])
    assert not r.accepted
    assert r.verdicts[0].reasons == [RejectReason.NO_CITATION]


def test_invented_span_id_rejected():
    r = checker().check_claims([Claim("الانحدار الخطي يتنبأ", ("s999",))])
    assert not r.accepted
    assert RejectReason.UNKNOWN_SPAN in r.verdicts[0].reasons


def test_empty_claim_and_empty_span_rejected():
    r = checker().check_claims(
        [Claim("  ", ("s1",)), Claim("الانحدار الخطي", ("s-empty",))]
    )
    assert r.verdicts[0].reasons == [RejectReason.EMPTY_CLAIM]
    assert RejectReason.EMPTY_SPAN in r.verdicts[1].reasons
    assert r.status() == "ABSTAINED"


def test_wrong_lecture_rejected_when_expected_set():
    r = checker(expected_lecture_id="lec-1").check_claims(
        [Claim("الشبكات العصبية طبقات متصلة", ("s3",))]
    )
    assert not r.accepted
    assert RejectReason.WRONG_LECTURE in r.verdicts[0].reasons


def test_summary_span_rejected_when_disallowed():
    r = checker(allow_summary_spans=False).check_claims(
        [Claim("الانحدار الخطي والتدرج", ("s-sum",))]
    )
    assert RejectReason.SUMMARY_ONLY in r.verdicts[0].reasons


def test_duplicate_span_id_with_different_content_poisons_registry():
    c = CitationChecker(
        [EvidenceSpan("d", "alpha beta"), EvidenceSpan("d", "gamma delta")]
    )
    r = c.check_claims([Claim("alpha beta", ("d",))])
    assert not r.accepted
    assert RejectReason.DUPLICATE_SPAN_ID in r.registry_errors


def test_no_claims_is_not_accepted():
    r = checker().check_claims([])
    assert not r.accepted and r.faithfulness_score == 0.0


# --- سلامة الاقتباس والإزاحات ---------------------------------------------


def test_verbatim_quote_accepted():
    text = SPANS[0].content_text
    start = text.index("يتنبأ")
    r = checker().check_claims(
        [
            Claim(
                "الانحدار الخطي يتنبأ بقيمة مستمرة",
                ("s1",),
                quote="يتنبأ بقيمة مستمرة",
                quote_span_id="s1",
                char_start=start,
                char_end=start + len("يتنبأ بقيمة مستمرة"),
            )
        ]
    )
    assert r.accepted


def test_fabricated_quote_rejected():
    r = checker().check_claims(
        [
            Claim(
                "الانحدار الخطي يتنبأ بقيمة مستمرة",
                ("s1",),
                quote="يتنبأ بقيمة منفصلة تماما",
                quote_span_id="s1",
            )
        ]
    )
    assert RejectReason.QUOTE_NOT_IN_SPAN in r.verdicts[0].reasons


def test_offset_mismatch_rejected():
    r = checker().check_claims(
        [
            Claim(
                "الانحدار الخطي يتنبأ بقيمة مستمرة",
                ("s1",),
                quote="يتنبأ بقيمة مستمرة",
                quote_span_id="s1",
                char_start=0,
                char_end=5,
            )
        ]
    )
    assert RejectReason.OFFSET_MISMATCH in r.verdicts[0].reasons


# --- الدعم: معجمي / أرقام / نفي -------------------------------------------


def test_unsupported_claim_with_real_citation_rejected():
    """citation حقيقي لكن الادعاء عن موضوع آخر = هلوسة مقنّعة."""
    r = checker().check_claims(
        [Claim("التمثيل الضوئي يحدث داخل البلاستيدات الخضراء", ("s1",))]
    )
    assert not r.accepted
    assert RejectReason.UNSUPPORTED in r.verdicts[0].reasons


def test_invented_number_rejected_even_with_high_overlap():
    r = checker().check_claims(
        [
            Claim(
                "Gradient descent updates weights with learning rate 0.5 "
                "for 100 epochs",
                ("s2",),
            )
        ]
    )
    assert not r.accepted
    assert RejectReason.NUMBER_NOT_IN_EVIDENCE in r.verdicts[0].reasons


def test_negation_flip_rejected():
    r = checker().check_claims([Claim("الانحدار الخطي لا يتنبأ بقيمة مستمرة", ("s1",))])
    assert RejectReason.NEGATION_MISMATCH in r.verdicts[0].reasons


def test_support_threshold_configurable():
    claim = Claim("الانحدار الخطي يتنبأ بقيمة مستمرة وبدقة عالية جدا", ("s1",))
    assert checker(min_support=0.9).check_claims([claim]).accepted is False
    assert checker(min_support=0.4).check_claims([claim]).accepted is True


def test_multiple_citations_pool_evidence():
    r = checker().check_claims(
        [Claim("الانحدار الخطي والشبكات العصبية طبقات", ("s1", "s3"))]
    )
    assert RejectReason.UNSUPPORTED not in r.verdicts[0].reasons


# --- طبقة NLI المحقونة -----------------------------------------------------


def test_entailment_fn_can_reject():
    c = CitationChecker(SPANS, entailment_fn=lambda premise, hyp: 0.1)
    r = c.check_claims([Claim("الانحدار الخطي يتنبأ بقيمة مستمرة", ("s1",))])
    assert not r.accepted
    assert RejectReason.NOT_ENTAILED in r.verdicts[0].reasons
    assert r.verdicts[0].entailment_score == 0.1


def test_entailment_fn_can_pass():
    c = CitationChecker(SPANS, entailment_fn=lambda premise, hyp: 0.95)
    r = c.check_claims([Claim("الانحدار الخطي يتنبأ بقيمة مستمرة", ("s1",))])
    assert r.accepted


# --- فحص إجابة نصية بـ citations مضمّنة ------------------------------------


def test_answer_all_sentences_cited_accepted():
    r = checker().check_answer(
        "الانحدار الخطي يتنبأ بقيمة مستمرة [s1]. "
        "Gradient descent updates weights for 100 epochs [s2]."
    )
    assert r.accepted, [v.detail for v in r.verdicts]


def test_answer_uncited_sentence_rejected_and_filtered():
    r = checker().check_answer(
        "الانحدار الخطي يتنبأ بقيمة مستمرة [s1]. وهو أفضل نموذج في العالم بلا منازع."
    )
    assert not r.accepted
    assert r.status() == "PARTIALLY_GROUNDED"
    assert r.faithfulness_score == 0.5
    grounded = r.grounded_answer()
    assert "يتنبأ" in grounded and "أفضل" not in grounded


def test_answer_abstention_sentence_exempt():
    r = checker().check_answer("المعلومة دي مش موجودة في المحاضرة.")
    assert r.verdicts == [] and not r.accepted  # لا ادعاءات = لا قبول


def test_answer_invented_citation_rejected():
    r = checker().check_answer("الانحدار الخطي يتنبأ بقيمة مستمرة [span-404].")
    assert not r.accepted
    assert RejectReason.UNKNOWN_SPAN in r.verdicts[0].reasons


def test_normalize_text_basics():
    assert normalize_text("الإِنْتْرُوبيا ١٢٣") == "الانتروبيا 123"
