"""
CogitoLearn addition 03 — Avatar Directive Bridge
==================================================
A single, transport-agnostic contract (``AvatarDirective``) that turns
pedagogy / verified-RAG outputs into everything an embodied tutor needs
for one utterance:

* ``spoken_text``  — TTS-ready text (no Markdown, length-capped),
* ``emotion`` + ``gesture`` (+ intensity / speaking rate / pause),
* ``visual_cue``   — what to point at / highlight (evidence span, page,
  normalised bounding box, or audio/video timestamps),
* grounding + mastery context, so the utterance stays auditable.

Design rules (mirroring ``common/contracts.py`` in the original repo):
Pydantic v2, ``str`` enums, immutable models, unknown fields rejected.
This module deliberately imports nothing from the original codebase: the
builder functions accept any object *or* mapping with the same field
names as ``ResponseFeedback`` (Service 4) / ``VerifiedResponse``
(Service 3), so it can be dropped into ``common/contracts.py`` later
without circular imports.  See README.md for the merge recipe.

Grounding policy enforced by the contract itself:
* EXPLAIN / CORRECT_MISCONCEPTION must cite >= 1 grounding span —
  the avatar may not state course content without evidence.
* ABSTAIN must cite nothing and show no visual cue — when retrieval
  abstains, the avatar says so instead of improvising.
* CORRECT_MISCONCEPTION must name the diagnosed misconception.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator



# --------------------------------------------------------------------------
# Contract types — single source of truth is common/contracts.py (wired).
# This module keeps only the builder functions; it re-exports the contract
# names so existing imports (tests, hologram player) keep working.
# --------------------------------------------------------------------------

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

from common.contracts import (  # noqa: E402,F401
    MAX_SPOKEN_CHARS,
    AvatarDirective,
    AvatarEmotion,
    AvatarGesture,
    DirectiveIntent,
    NextAction,
    NormalisedBBox,
    VisualCue,
    VisualCueKind,
)


# --------------------------------------------------------------------------
# Builders — pure functions over duck-typed inputs (object or mapping)
# --------------------------------------------------------------------------


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


_MD = re.compile(r"(\*\*|__|`+|^#{1,6}\s+|\[[^\]]*\]\([^)]*\))", re.MULTILINE)


def clean_spoken(text: str, limit: int = MAX_SPOKEN_CHARS) -> str:
    """Strip Markdown and truncate at a sentence/word boundary for TTS."""
    text = _MD.sub("", text or "")
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    for sep in ("。", ". ", "؟ ", "! ", "، ", " "):
        idx = cut.rfind(sep)
        if idx > limit // 2:
            return cut[: idx + len(sep)].strip()
    return cut.strip()


def from_mcq_feedback(
    feedback: Any, question: Any = None, language: str = "ar-EG"
) -> AvatarDirective:
    """Map Service-4 ``ResponseFeedback`` (+ its ``MCQQuestion``) to a directive."""
    grounding = list(_get(question, "grounding_span_ids", []) or [])
    correct = bool(_get(feedback, "is_correct"))
    before = _get(feedback, "previous_mastery")
    after = _get(feedback, "updated_mastery")
    message = clean_spoken(_get(feedback, "feedback_message", "") or "")
    common = {
        "student_id": _get(feedback, "student_id"),
        "concept_id": _get(feedback, "concept_id"),
        "language": language,
        "mastery_before": before,
        "mastery_after": after,
    }
    if correct:
        mastered = after is not None and after >= 0.85
        return AvatarDirective(
            intent=(
                DirectiveIntent.CELEBRATE_MASTERY
                if mastered
                else DirectiveIntent.ENCOURAGE
            ),
            spoken_text=message or "إجابة صحيحة، أحسنت.",
            emotion=(
                AvatarEmotion.CELEBRATORY if mastered else AvatarEmotion.ENCOURAGING
            ),
            emotion_intensity=0.9 if mastered else 0.7,
            gesture=(AvatarGesture.CELEBRATE if mastered else AvatarGesture.NOD),
            grounding_span_ids=grounding,
            next_action=NextAction.CONTINUE,
            **common,
        )
    misconception_id = _get(feedback, "misconception_id")
    explanation = clean_spoken(_get(feedback, "misconception_explanation", "") or "")
    spoken = clean_spoken(
        " ".join(
            p
            for p in (message or "ليست الإجابة الصحيحة، دعنا نراجعها معًا.", explanation)
            if p
        )
    )
    if misconception_id and grounding:
        cue = VisualCue(
            kind=VisualCueKind.HIGHLIGHT_SPAN,
            span_id=grounding[0],
            label_ar="الدليل من المحاضرة",
        )
        return AvatarDirective(
            intent=DirectiveIntent.CORRECT_MISCONCEPTION,
            spoken_text=spoken,
            emotion=AvatarEmotion.CONCERNED,
            emotion_intensity=0.6,
            gesture=AvatarGesture.POINT_TO_EVIDENCE,
            visual_cue=cue,
            grounding_span_ids=grounding,
            misconception_id=misconception_id,
            next_action=NextAction.RETRY,
            **common,
        )
    # Wrong answer but no diagnosis/evidence: encourage + retry, never
    # fabricate a correction the system cannot ground.
    return AvatarDirective(
        intent=DirectiveIntent.ENCOURAGE,
        spoken_text=spoken,
        emotion=AvatarEmotion.WARM,
        emotion_intensity=0.6,
        gesture=AvatarGesture.OPEN_PALM,
        misconception_id=misconception_id,
        next_action=NextAction.RETRY,
        **common,
    )


def from_verified_response(response: Any, language: str = "ar-EG") -> AvatarDirective:
    """Map Service-3 ``VerifiedResponse`` to a directive (abstention-safe)."""
    status = str(_get(response, "status", "") or "").upper()
    claims = _get(response, "claims", []) or []
    grounding: list[str] = []
    for claim in claims:
        if _get(claim, "is_entailed"):
            grounding.extend(_get(claim, "cited_span_ids", []) or [])
    if status == "ABSTAINED" or not grounding:
        return AvatarDirective(
            intent=DirectiveIntent.ABSTAIN,
            spoken_text=(
                "لا أجد في مواد المحاضرة دليلًا كافيًا للإجابة "
                "عن هذا السؤال بثقة، جرّب صياغته بشكل آخر."
            ),
            language=language,
            emotion=AvatarEmotion.CALM,
            emotion_intensity=0.4,
            gesture=AvatarGesture.THINK,
            next_action=NextAction.NONE,
        )
    answer = clean_spoken(_get(response, "verified_answer", "") or "")
    return AvatarDirective(
        intent=DirectiveIntent.EXPLAIN,
        spoken_text=answer or "إليك الشرح من مواد المحاضرة.",
        language=language,
        emotion=AvatarEmotion.WARM,
        emotion_intensity=0.5,
        gesture=AvatarGesture.POINT_TO_EVIDENCE,
        visual_cue=VisualCue(
            kind=VisualCueKind.HIGHLIGHT_SPAN,
            span_id=grounding[0],
            label_ar="موضع الدليل",
        ),
        grounding_span_ids=grounding,
        next_action=NextAction.LISTEN,
    )


def from_due_reviews(
    student_id: str, due: Sequence[Any], language: str = "ar-EG"
) -> AvatarDirective:
    """Map FSRS due-review list (``StudentConceptMastery`` items) to a reminder."""
    count = len(due)
    if count == 0:
        return AvatarDirective(
            student_id=student_id,
            intent=DirectiveIntent.ENCOURAGE,
            spoken_text="لا توجد مراجعات مستحقة الآن، عمل رائع.",
            language=language,
            emotion=AvatarEmotion.ENCOURAGING,
            gesture=AvatarGesture.NOD,
            next_action=NextAction.CONTINUE,
        )
    return AvatarDirective(
        student_id=student_id,
        intent=DirectiveIntent.REVIEW_REMINDER,
        spoken_text=(
            f"لديك {count} مراجعة مستحقة اليوم، لنبدأ بها قبل أن يضعف تذكّرك لها."
        ),
        language=language,
        emotion=AvatarEmotion.CURIOUS,
        emotion_intensity=0.6,
        gesture=AvatarGesture.OPEN_PALM,
        visual_cue=VisualCue(
            kind=VisualCueKind.SHOW_PROGRESS, label_ar="المراجعات المستحقة"
        ),
        next_action=NextAction.REVIEW,
    )


# --------------------------------------------------------------------------
# Hologram-page payload (Pepper's-ghost pyramid: black bg, 4 rotations)
# --------------------------------------------------------------------------


def to_hologram_payload(directive: AvatarDirective, character_asset: str | None = None) -> dict:
    """JSON-ready payload for the hologram page / offline avatar player.

    The page renders the same avatar four times rotated 0/90/180/270 on a
    pure-black background (Pepper's-ghost pyramid); ``visual`` tells it
    what evidence to highlight beside the pyramid, ``tts`` how to speak.
    Provider-specific adapters (e.g. a live avatar SDK) map ``emotion`` /
    ``gesture`` from here — this payload itself is provider-neutral.
    """
    cue = directive.visual_cue
    return {
        "schema_version": directive.schema_version,
        "directive_id": directive.directive_id,
        "intent": directive.intent.value,
        "text": directive.spoken_text,
        "emotion": directive.emotion.value,
        "emotion_intensity": directive.emotion_intensity,
        "gesture": directive.gesture.value,
        "tts": {
            "language": directive.language,
            "rate": directive.speaking_rate,
            "pause_after_ms": directive.pause_after_ms,
        },
        "visual": {
            "kind": cue.kind.value,
            "span_id": cue.span_id,
            "lecture_id": cue.lecture_id,
            "page_no": cue.page_no,
            "bbox": cue.bbox.model_dump() if cue.bbox else None,
            "start_ms": cue.start_ms,
            "end_ms": cue.end_ms,
            "label_ar": cue.label_ar,
        },
        "grounding_span_ids": list(directive.grounding_span_ids),
        "next_action": directive.next_action.value,
        # Ready-made VRM character is preferred over designing from
        # scratch (hologram plan); asset path/URL is supplied by the
        # display layer, None until a character is chosen.
        "character": {
            "format": "VRM",
            "source": "ready_made",
            "asset": character_asset,
        },
        "pyramid": {
            "background": "#000000",
            "views": 4,
            "rotations_deg": [0, 90, 180, 270],
        },
    }
