"""Avatar bridge (add03) — builders wired into Service 4.

Contract types live in ``common.contracts`` (AvatarDirective & friends);
the pure builder functions stay in the add03 addition and are re-exported
here so the coordinator and the FastAPI avatar router have one import
site. Hologram plan ownership: Mohamed — ready-made VRM character
(preferred over designing from scratch), Mohamed Alaa — hologram
display, Nour — voice conversation, Ammar — RAG linking, Yomna — final
integration & testing. A real person's face/voice remains gated on
documented consent; the bridge works unchanged with a generic avatar.
"""

from __future__ import annotations

from common.additions_loader import load_addition
from common.contracts import AvatarDirective  # noqa: F401  (re-export)

_mod = load_addition(
    "4_adaptive_pedagogy", "add03_avatar_directive", "avatar_directive.py"
)

clean_spoken = _mod.clean_spoken
from_mcq_feedback = _mod.from_mcq_feedback
from_verified_response = _mod.from_verified_response
from_due_reviews = _mod.from_due_reviews
to_hologram_payload = _mod.to_hologram_payload

__all__ = [
    "AvatarDirective",
    "clean_spoken",
    "from_mcq_feedback",
    "from_verified_response",
    "from_due_reviews",
    "to_hologram_payload",
]
