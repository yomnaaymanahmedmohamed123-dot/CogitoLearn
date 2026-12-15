"""Avatar bridge routes (add03) — Service 5 gateway.

POST /pedagogy/avatar-directive/mcq-feedback
    Body: {student_id, question: MCQQuestion, selected_option_id,
           confidence?} -> {feedback, avatar_directive, hologram}
GET  /pedagogy/avatar-directive/due-reviews/{student_id}
    -> hologram payload (Pepper's-ghost pyramid + ready-made VRM slot)

Ownership: Mohamed — VRM character, Mohamed Alaa — hologram display,
Nour — voice conversation, Ammar — RAG linking, Yomna — final
integration & testing. The coordinator is resolved lazily so importing
this router never constructs the heavy service registry (tests inject a
coordinator via ``create_avatar_router``).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common.additions_loader import load_addition  # noqa: E402
from common.contracts import MCQQuestion  # noqa: E402

_avatar = load_addition(
    "4_adaptive_pedagogy", "add03_avatar_directive", "avatar_directive.py"
)


class MCQFeedbackRequest(BaseModel):
    student_id: str
    question: MCQQuestion
    selected_option_id: str
    confidence: Optional[float] = None
    character_asset: Optional[str] = None


def _default_coordinator():
    from api_routes.services_registry import pedagogy_coordinator

    return pedagogy_coordinator


def create_avatar_router(coordinator: Any = None) -> APIRouter:
    router = APIRouter(prefix="/pedagogy/avatar-directive", tags=["Avatar Bridge"])

    def coord():
        return coordinator if coordinator is not None else _default_coordinator()

    @router.post("/mcq-feedback")
    def mcq_feedback(req: MCQFeedbackRequest):
        try:
            feedback = coord().process_mcq_response(
                student_id=req.student_id,
                question=req.question,
                selected_option_id=req.selected_option_id,
                confidence=req.confidence,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        directive = _avatar.from_mcq_feedback(feedback, req.question)
        return {
            "feedback": feedback.model_dump(mode="json"),
            "avatar_directive": directive.model_dump(mode="json"),
            "hologram": _avatar.to_hologram_payload(
                directive,
                character_asset=req.character_asset
                or os.getenv("COGITOLEARN_AVATAR_VRM_ASSET"),
            ),
        }

    @router.get("/due-reviews/{student_id}")
    def due_reviews(student_id: str, character_asset: Optional[str] = None):
        try:
            due = coord().get_due_reviews(student_id)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))
        directive = _avatar.from_due_reviews(student_id, due)
        return {
            "student_id": student_id,
            "due_count": len(due),
            "avatar_directive": directive.model_dump(mode="json"),
            "hologram": _avatar.to_hologram_payload(
                directive,
                character_asset=character_asset
                or os.getenv("COGITOLEARN_AVATAR_VRM_ASSET"),
            ),
        }

    return router


router = create_avatar_router()
