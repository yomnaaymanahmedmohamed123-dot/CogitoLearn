"""Tests for addition 03 — Avatar Directive Bridge.

Run:  python -m pytest test_avatar_directive.py -q
Inputs mimic the real shapes: ResponseFeedback / MCQQuestion (Service 4)
and VerifiedResponse / AtomicClaim (Service 3) from common/contracts.py.
"""

import pytest
from avatar_directive import (
    AvatarDirective,
    AvatarGesture,
    DirectiveIntent,
    NormalisedBBox,
    VisualCue,
    VisualCueKind,
    clean_spoken,
    from_due_reviews,
    from_mcq_feedback,
    from_verified_response,
    to_hologram_payload,
)
from pydantic import ValidationError

FEEDBACK_WRONG = {
    "student_id": "s1",
    "concept_id": "C_ATTENTION",
    "item_id": "q1",
    "is_correct": False,
    "selected_option_id": "o2",
    "correct_option_id": "o1",
    "misconception_id": "MISC_TOKENIZATION_CONFUSION",
    "misconception_explanation": "الانتباه لا يقلل حجم المفردات.",
    "previous_mastery": 0.40,
    "updated_mastery": 0.35,
    "mastery_level": "LEARNING",
    "next_review_due": None,
    "feedback_message": "ليست الإجابة الصحيحة.",
}
QUESTION = {
    "item_id": "q1",
    "concept_id": "C_ATTENTION",
    "grounding_span_ids": ["span-1", "span-2"],
}


# --- contract basics -------------------------------------------------------


def test_minimal_directive_defaults():
    d = AvatarDirective(intent=DirectiveIntent.ENCOURAGE, spoken_text="أحسنت، أكمل.")
    assert d.schema_version == "1.0" and d.directive_id
    assert d.language == "ar-EG" and d.visual_cue.kind is VisualCueKind.NONE


def test_json_round_trip():
    d = from_mcq_feedback(FEEDBACK_WRONG, QUESTION)
    assert AvatarDirective.model_validate_json(d.model_dump_json()) == d


def test_immutable_and_no_unknown_fields():
    d = AvatarDirective(intent=DirectiveIntent.ENCOURAGE, spoken_text="تمام.")
    with pytest.raises(ValidationError):
        d.spoken_text = "تغيير"
    with pytest.raises(ValidationError):
        AvatarDirective(
            intent=DirectiveIntent.ENCOURAGE, spoken_text="تمام.", surprise_field=1
        )


@pytest.mark.parametrize("text", ["", "   ", "انظر https://example.com", "```code```"])
def test_spoken_text_rejects_blank_url_code(text):
    with pytest.raises(ValidationError):
        AvatarDirective(intent=DirectiveIntent.ENCOURAGE, spoken_text=text)


def test_spoken_text_length_cap():
    with pytest.raises(ValidationError):
        AvatarDirective(intent=DirectiveIntent.ENCOURAGE, spoken_text="أ" * 601)


@pytest.mark.parametrize(
    "field,value",
    [
        ("emotion_intensity", 1.5),
        ("speaking_rate", 2.0),
        ("mastery_after", -0.1),
        ("pause_after_ms", 9000),
    ],
)
def test_numeric_ranges(field, value):
    with pytest.raises(ValidationError):
        AvatarDirective(
            intent=DirectiveIntent.ENCOURAGE, spoken_text="تمام.", **{field: value}
        )


# --- grounding policy ------------------------------------------------------


def test_explain_requires_grounding():
    with pytest.raises(ValidationError):
        AvatarDirective(intent=DirectiveIntent.EXPLAIN, spoken_text="الشرح كذا.")


def test_correct_misconception_requires_id_and_grounding():
    with pytest.raises(ValidationError):  # no misconception_id
        AvatarDirective(
            intent=DirectiveIntent.CORRECT_MISCONCEPTION,
            spoken_text="انتبه.",
            grounding_span_ids=["s"],
        )
    with pytest.raises(ValidationError):  # no grounding
        AvatarDirective(
            intent=DirectiveIntent.CORRECT_MISCONCEPTION,
            spoken_text="انتبه.",
            misconception_id="M1",
        )


def test_abstain_cites_nothing_and_shows_nothing():
    with pytest.raises(ValidationError):
        AvatarDirective(
            intent=DirectiveIntent.ABSTAIN,
            spoken_text="لا أعرف.",
            grounding_span_ids=["s"],
        )
    with pytest.raises(ValidationError):
        AvatarDirective(
            intent=DirectiveIntent.ABSTAIN,
            spoken_text="لا أعرف.",
            visual_cue=VisualCue(kind=VisualCueKind.SHOW_DIAGRAM),
        )


def test_point_gesture_requires_visual_cue():
    with pytest.raises(ValidationError):
        AvatarDirective(
            intent=DirectiveIntent.ENCOURAGE,
            spoken_text="انظر هنا.",
            gesture=AvatarGesture.POINT_TO_EVIDENCE,
        )


def test_grounding_deduped_in_order():
    d = AvatarDirective(
        intent=DirectiveIntent.EXPLAIN,
        spoken_text="شرح.",
        grounding_span_ids=["a", "b", "a", ""],
    )
    assert d.grounding_span_ids == ["a", "b"]


# --- visual cue / bbox -----------------------------------------------------


def test_highlight_span_requires_span_id():
    with pytest.raises(ValidationError):
        VisualCue(kind=VisualCueKind.HIGHLIGHT_SPAN)


def test_bbox_must_be_normalised_and_ordered():
    assert NormalisedBBox(x0=0.1, y0=0.2, x1=0.9, y1=0.8).x1 == 0.9
    with pytest.raises(ValidationError):
        NormalisedBBox(x0=0.9, y0=0.2, x1=0.1, y1=0.8)  # inverted
    with pytest.raises(ValidationError):
        NormalisedBBox(x0=0, y0=0, x1=1.4, y1=1)  # out of range


def test_cue_timestamps_must_pair_and_order():
    with pytest.raises(ValidationError):
        VisualCue(kind=VisualCueKind.HIGHLIGHT_SPAN, span_id="s", start_ms=1000)
    with pytest.raises(ValidationError):
        VisualCue(
            kind=VisualCueKind.HIGHLIGHT_SPAN, span_id="s", start_ms=2000, end_ms=1000
        )


# --- builders --------------------------------------------------------------


def test_builder_wrong_with_misconception_points_at_evidence():
    d = from_mcq_feedback(FEEDBACK_WRONG, QUESTION)
    assert d.intent is DirectiveIntent.CORRECT_MISCONCEPTION
    assert d.misconception_id == "MISC_TOKENIZATION_CONFUSION"
    assert d.visual_cue.span_id == "span-1"
    assert d.gesture is AvatarGesture.POINT_TO_EVIDENCE
    assert "لا يقلل حجم المفردات" in d.spoken_text
    assert d.mastery_before == 0.40 and d.mastery_after == 0.35


def test_builder_wrong_without_evidence_never_fabricates_correction():
    d = from_mcq_feedback(FEEDBACK_WRONG, question=None)
    assert d.intent is DirectiveIntent.ENCOURAGE
    assert d.visual_cue.kind is VisualCueKind.NONE


def test_builder_correct_and_mastery_celebration():
    fb = dict(
        FEEDBACK_WRONG,
        is_correct=True,
        misconception_id=None,
        feedback_message="إجابة صحيحة.",
        updated_mastery=0.60,
    )
    assert from_mcq_feedback(fb, QUESTION).intent is DirectiveIntent.ENCOURAGE
    fb["updated_mastery"] = 0.92
    d = from_mcq_feedback(fb, QUESTION)
    assert d.intent is DirectiveIntent.CELEBRATE_MASTERY
    assert d.gesture is AvatarGesture.CELEBRATE


def test_builder_verified_response_explains_with_entailed_spans_only():
    resp = {
        "query": "ما الانتباه؟",
        "draft_answer": "x",
        "verified_answer": "**الانتباه** يربط الكلمات ببعضها.",
        "status": "VERIFIED",
        "faithfulness_score": 0.95,
        "claims": [
            {
                "claim_id": "c1",
                "statement": "s",
                "cited_span_ids": ["span-9", "span-9"],
                "is_entailed": True,
            },
            {
                "claim_id": "c2",
                "statement": "s",
                "cited_span_ids": ["span-bad"],
                "is_entailed": False,
            },
        ],
    }
    d = from_verified_response(resp)
    assert d.intent is DirectiveIntent.EXPLAIN
    assert d.grounding_span_ids == ["span-9"]  # un-entailed claim excluded
    assert "**" not in d.spoken_text  # Markdown stripped for TTS


@pytest.mark.parametrize(
    "resp",
    [
        {"status": "ABSTAINED", "verified_answer": "", "claims": []},
        {
            "status": "VERIFIED",
            "verified_answer": "ادعاء بلا دليل.",
            "claims": [
                {
                    "claim_id": "c",
                    "statement": "s",
                    "cited_span_ids": ["x"],
                    "is_entailed": False,
                }
            ],
        },
    ],
)
def test_builder_abstains_without_entailed_evidence(resp):
    d = from_verified_response(resp)
    assert d.intent is DirectiveIntent.ABSTAIN
    assert d.grounding_span_ids == []
    assert d.visual_cue.kind is VisualCueKind.NONE


def test_builder_due_reviews_empty_and_nonempty():
    assert from_due_reviews("s1", []).intent is DirectiveIntent.ENCOURAGE
    due = [{"concept_id": "C1"}, {"concept_id": "C2"}, {"concept_id": "C3"}]
    d = from_due_reviews("s1", due)
    assert d.intent is DirectiveIntent.REVIEW_REMINDER
    assert "3" in d.spoken_text
    assert d.visual_cue.kind is VisualCueKind.SHOW_PROGRESS


def test_clean_spoken_truncates_at_boundary():
    out = clean_spoken("جملة أولى كاملة. " + "كلمة " * 300)
    assert len(out) <= 600 and out.startswith("جملة أولى")


# --- hologram payload ------------------------------------------------------


def test_hologram_payload_shape():
    payload = to_hologram_payload(from_mcq_feedback(FEEDBACK_WRONG, QUESTION))
    assert payload["pyramid"] == {
        "background": "#000000",
        "views": 4,
        "rotations_deg": [0, 90, 180, 270],
    }
    assert payload["visual"]["kind"] == "highlight_span"
    assert payload["visual"]["span_id"] == "span-1"
    assert payload["tts"]["language"] == "ar-EG"
    assert payload["emotion"] == "concerned"
    assert payload["next_action"] == "retry"
