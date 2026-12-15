"""
CogitoLearn - Central Domain Contracts & Unified Schemas
=========================================================
This module defines the immutable Pydantic v2 data contracts exchanged
between the 5 decoupled domain services, ensuring zero circular dependencies
and contract-first isolation.
"""

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import List, Dict, Optional, Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# BGE-M3 dense embedding dimension — the single settled contract (add08).
# Any embedder producing a different size (e.g. 768) is the wrong model;
# never pad/truncate vectors to fit. See services/2_memory_and_pkg.
EMBEDDING_DIMENSION = 1024
MAX_SPOKEN_CHARS = 600


# ==========================================
# 1. Modality & Parsing Contracts
# ==========================================

class MediaModality(str, Enum):
    PDF = "PDF"
    DOCX = "DOCX"
    AUDIO = "AUDIO"
    VIDEO = "VIDEO"
    SLIDES = "SLIDES"


class BoundingBox(BaseModel):
    x0: float
    y0: float
    x1: float
    y1: float


class EvidenceSpan(BaseModel):
    span_id: str = Field(..., description="Unique UUID for this text/formula span")
    lecture_id: str
    hierarchy_level: int = Field(0, description="0: Micro-Chunk, 1: Parent Section, 2: RAPTOR Summary")
    modality_kind: str = Field("PROSE", description="PROSE, LATEX_EQ, TABLE_MD, DIAGRAM_AST, ASR_SPAN")
    content_text: str
    page_no: Optional[int] = None
    bbox: Optional[BoundingBox] = None
    start_ms: Optional[int] = None
    end_ms: Optional[int] = None
    qdrant_point_id: Optional[str] = None


class UnifiedDocumentAST(BaseModel):
    lecture_id: str
    course_id: str
    title: str
    modality: MediaModality
    total_spans: int
    spans: List[EvidenceSpan] = Field(default_factory=list)
    raw_markdown: Optional[str] = None


# ==========================================
# 2. Pedagogical Knowledge Graph (PKG) Contracts
# ==========================================

class ConceptType(str, Enum):
    DEFINITION = "DEFINITION"
    THEOREM = "THEOREM"
    ALGORITHM = "ALGORITHM"
    FORMULA = "FORMULA"


class RelationType(str, Enum):
    PREREQUISITE_OF = "PREREQUISITE_OF"
    DERIVED_FROM = "DERIVED_FROM"
    CONTRASTS_WITH = "CONTRASTS_WITH"


class PKGConcept(BaseModel):
    concept_id: str
    course_id: str
    name_ar: str
    name_en: str
    concept_type: ConceptType
    base_difficulty: float = 0.50


class PKGEdge(BaseModel):
    edge_id: str
    src_concept_id: str
    dst_concept_id: str
    relation_type: RelationType
    provenance_span_ids: List[str] = Field(..., min_length=1, description="Direct provenance spans grounding this relation")
    entailment_conf: float = Field(..., ge=0.0, le=1.0)


# ==========================================
# 3. Retrieval & Routing Contracts
# ==========================================

class RetrievalStatus(str, Enum):
    SUFFICIENT = "SUFFICIENT"
    PARTIAL = "PARTIAL"
    ABSTAIN = "ABSTAIN"


class QueryPlan(BaseModel):
    query: str
    route: str
    sub_queries: List[str] = Field(default_factory=list)
    filters: Dict[str, Any] = Field(default_factory=dict)


class RetrievalBundle(BaseModel):
    status: RetrievalStatus
    spans: List[EvidenceSpan] = Field(default_factory=list)
    plan: Optional[QueryPlan] = None
    abstention_reason: Optional[str] = None


# ==========================================
# 4. Verified Response & Verification Gate
# ==========================================

class AtomicClaim(BaseModel):
    claim_id: str
    statement: str
    cited_span_ids: List[str]
    is_entailed: bool = False
    is_algebraically_verified: bool = False


class VerifiedResponse(BaseModel):
    query: str
    draft_answer: str
    verified_answer: str
    status: str  # "VERIFIED", "PARTIALLY_GROUNDED", "ABSTAINED"
    faithfulness_score: float
    claims: List[AtomicClaim] = Field(default_factory=list)
    contradictions_detected: List[str] = Field(default_factory=list)


# ==========================================
# 5. Pedagogy & Assessment Contracts
# ==========================================

class BloomLevel(str, Enum):
    REMEMBER = "REMEMBER"
    UNDERSTAND = "UNDERSTAND"
    APPLY = "APPLY"
    ANALYZE = "ANALYZE"
    EVALUATE = "EVALUATE"


class MCQOption(BaseModel):
    option_id: str
    text: str
    is_correct: bool
    misconception_id: Optional[str] = None
    misconception_explanation: Optional[str] = None


class MCQQuestion(BaseModel):
    item_id: str
    concept_id: str
    stem: str
    bloom_level: BloomLevel
    options: List[MCQOption]
    explanation: str
    grounding_span_ids: List[str] = Field(default_factory=list)


class RubricCriterion(BaseModel):
    name: str
    description: str
    max_score: float


class EssayQuestion(BaseModel):
    item_id: str
    concept_id: str
    stem: str
    bloom_level: BloomLevel
    model_answer: str
    rubric: List[RubricCriterion]
    grounding_span_ids: List[str] = Field(default_factory=list)


class StudentConceptMastery(BaseModel):
    student_id: str
    concept_id: str
    bkt_p_mastery: float = 0.15
    bkt_p_slip: float = 0.10
    bkt_p_guess: float = 0.20
    bkt_p_transit: float = 0.15
    fsrs_stability: float = 1.0
    fsrs_difficulty: float = 5.0
    next_review_due: Optional[str] = None
    # Stamped by both FSRS schedulers on every review (add01/add09 read it
    # to compute elapsed days instead of estimating from next_review_due).
    last_review_at: Optional[str] = None
    diagnosed_misconceptions: List[str] = Field(default_factory=list)


# ==========================================
# 6. Avatar Directive Contracts (add03 bridge)
# ==========================================
# Moved verbatim from
# services/4_adaptive_pedagogy/additions/add03_avatar_directive/
# avatar_directive.py, which now imports these types from here.
# Builder functions live in services/4_adaptive_pedagogy/avatar_bridge.py.
# Ownership (hologram plan): Mohamed — ready-made VRM character (preferred
# over designing from scratch); Mohamed Alaa — hologram display;
# Nour — voice conversation; Ammar — RAG linking; Yomna — final
# integration & testing. A real person's face/voice stays gated on
# documented consent; this contract works unchanged with a generic avatar.


class DirectiveIntent(str, Enum):
    EXPLAIN = "EXPLAIN"
    ENCOURAGE = "ENCOURAGE"
    CORRECT_MISCONCEPTION = "CORRECT_MISCONCEPTION"
    ASK_QUESTION = "ASK_QUESTION"
    HINT = "HINT"
    REVIEW_REMINDER = "REVIEW_REMINDER"
    CELEBRATE_MASTERY = "CELEBRATE_MASTERY"
    ABSTAIN = "ABSTAIN"


class AvatarEmotion(str, Enum):
    NEUTRAL = "neutral"
    WARM = "warm"
    ENCOURAGING = "encouraging"
    CURIOUS = "curious"
    CONCERNED = "concerned"
    CELEBRATORY = "celebratory"
    CALM = "calm"


class AvatarGesture(str, Enum):
    IDLE = "idle"
    NOD = "nod"
    POINT_TO_EVIDENCE = "point_to_evidence"
    OPEN_PALM = "open_palm"
    THINK = "think"
    CELEBRATE = "celebrate"


class VisualCueKind(str, Enum):
    NONE = "none"
    HIGHLIGHT_SPAN = "highlight_span"
    SHOW_DIAGRAM = "show_diagram"
    SHOW_QUESTION = "show_question"
    SHOW_PROGRESS = "show_progress"


class NextAction(str, Enum):
    LISTEN = "listen"
    ANSWER_MCQ = "answer_mcq"
    RETRY = "retry"
    REVIEW = "review"
    CONTINUE = "continue"
    NONE = "none"


class NormalisedBBox(BaseModel):
    """0..1 page coordinates; separate from BoundingBox (range-checked)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x0: float = Field(..., ge=0.0, le=1.0)
    y0: float = Field(..., ge=0.0, le=1.0)
    x1: float = Field(..., ge=0.0, le=1.0)
    y1: float = Field(..., ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _ordered(self) -> "NormalisedBBox":
        if self.x1 <= self.x0 or self.y1 <= self.y0:
            raise ValueError("bbox must satisfy x1 > x0 and y1 > y0")
        return self


class VisualCue(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: VisualCueKind = VisualCueKind.NONE
    span_id: Optional[str] = None
    lecture_id: Optional[str] = None
    page_no: Optional[int] = Field(default=None, ge=1)
    bbox: Optional[NormalisedBBox] = None
    start_ms: Optional[int] = Field(default=None, ge=0)
    end_ms: Optional[int] = Field(default=None, ge=0)
    label_ar: Optional[str] = Field(default=None, max_length=120)

    @model_validator(mode="after")
    def _consistent(self) -> "VisualCue":
        if self.kind is VisualCueKind.HIGHLIGHT_SPAN and not self.span_id:
            raise ValueError("highlight_span cue requires span_id")
        if self.kind is VisualCueKind.NONE and (self.span_id or self.bbox):
            raise ValueError("kind=none cue must not carry span_id/bbox")
        if (self.start_ms is None) != (self.end_ms is None):
            raise ValueError("start_ms and end_ms must be given together")
        if self.start_ms is not None and self.end_ms <= self.start_ms:
            raise ValueError("end_ms must be greater than start_ms")
        return self


class AvatarDirective(BaseModel):
    """One utterance of the embodied tutor. Immutable once built."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    directive_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    student_id: Optional[str] = None
    concept_id: Optional[str] = None
    intent: DirectiveIntent

    spoken_text: str = Field(..., min_length=1, max_length=MAX_SPOKEN_CHARS)
    language: Literal["ar-EG", "ar", "en"] = "ar-EG"
    emotion: AvatarEmotion = AvatarEmotion.WARM
    emotion_intensity: float = Field(default=0.5, ge=0.0, le=1.0)
    gesture: AvatarGesture = AvatarGesture.IDLE
    speaking_rate: float = Field(default=1.0, ge=0.75, le=1.25)
    pause_after_ms: int = Field(default=400, ge=0, le=5000)

    visual_cue: VisualCue = Field(default_factory=VisualCue)
    grounding_span_ids: List[str] = Field(default_factory=list)
    misconception_id: Optional[str] = None
    mastery_before: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    mastery_after: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    next_action: NextAction = NextAction.LISTEN

    @field_validator("spoken_text")
    @classmethod
    def _spoken_is_tts_ready(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("spoken_text must not be blank")
        if "```" in v or "http://" in v or "https://" in v:
            raise ValueError("spoken_text must not contain code fences or URLs")
        return v

    @field_validator("grounding_span_ids")
    @classmethod
    def _dedup_grounding(cls, v: List[str]) -> List[str]:
        seen: List[str] = []
        for span_id in v:
            if span_id and span_id not in seen:
                seen.append(span_id)
        return seen

    @model_validator(mode="after")
    def _grounding_policy(self) -> "AvatarDirective":
        if (
            self.intent
            in (DirectiveIntent.EXPLAIN, DirectiveIntent.CORRECT_MISCONCEPTION)
            and not self.grounding_span_ids
        ):
            raise ValueError(f"{self.intent.value} requires >=1 grounding_span_id")
        if (
            self.intent is DirectiveIntent.CORRECT_MISCONCEPTION
            and not self.misconception_id
        ):
            raise ValueError("CORRECT_MISCONCEPTION requires misconception_id")
        if self.intent is DirectiveIntent.ABSTAIN:
            if self.grounding_span_ids:
                raise ValueError("ABSTAIN must not cite grounding spans")
            if self.visual_cue.kind is not VisualCueKind.NONE:
                raise ValueError("ABSTAIN must not carry a visual cue")
        if (
            self.gesture is AvatarGesture.POINT_TO_EVIDENCE
            and self.visual_cue.kind is VisualCueKind.NONE
        ):
            raise ValueError("point_to_evidence gesture requires a visual cue")
        return self
