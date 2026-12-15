"""CogitoLearn paper features — three additions integrated with Service 4.

1. AdaptiveQuestionPlanner   — mastery/theta-banded Bloom question plans
2. TextMisconceptionDetector — free-text (Arabic/English) misconception scan
3. ReviewSessionBuilder      — time-budgeted FSRS-5 review queue

All three consume and return the original project's contracts and engines;
the original repository is not modified.  See README.md.
"""

from adaptive_question_planner import AdaptiveAssessmentPlan, AdaptiveQuestionPlanner
from review_session_builder import ReviewSession, ReviewSessionBuilder
from text_misconception_detector import (
    TextMisconceptionDetector,
    TextMisconceptionHit,
)

__all__ = [
    "AdaptiveAssessmentPlan",
    "AdaptiveQuestionPlanner",
    "ReviewSession",
    "ReviewSessionBuilder",
    "TextMisconceptionDetector",
    "TextMisconceptionHit",
]
