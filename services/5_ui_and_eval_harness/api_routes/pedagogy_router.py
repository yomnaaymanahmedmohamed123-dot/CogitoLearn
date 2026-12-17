import logging
import re
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from common.contracts import MCQQuestion, EssayQuestion, PKGConcept, ConceptType, EvidenceSpan
from api_routes.services_registry import pedagogy_coordinator, lecture_store

router = APIRouter(prefix="/pedagogy", tags=["Pedagogy"])
logger = logging.getLogger(__name__)


def _normalize_span(raw, lecture_id):
    if isinstance(raw, EvidenceSpan):
        return raw

    data = raw.model_dump() if hasattr(raw, "model_dump") else dict(raw)

    if "content_text" not in data:
        data["content_text"] = data.get("text", data.get("content", ""))

    if "page_no" not in data:
        data["page_no"] = data.get("page_number")

    data.setdefault("lecture_id", lecture_id)
    data.setdefault("hierarchy_level", 0)
    data.setdefault("modality_kind", "PROSE")

    return EvidenceSpan.model_validate(data)


def _normalize_concept(raw):
    if isinstance(raw, PKGConcept):
        return raw

    data = raw.model_dump() if hasattr(raw, "model_dump") else dict(raw)
    return PKGConcept.model_validate(data)


class QuizGenerationRequest(BaseModel):
    lecture_id: str
    concept_id: Optional[str] = None
    include_essay: bool = True
    questions_per_bloom_level: int = 1


class MCQSubmissionRequest(BaseModel):
    student_id: str
    question: MCQQuestion
    selected_option_id: str


class EssaySubmissionRequest(BaseModel):
    student_id: str
    question: EssayQuestion
    student_answer: str


def _coerce_spans(raw_spans):
    """The ingestion route stores spans as plain dicts; Service 4 engines expect
    EvidenceSpan models, so convert them before handing them over."""
    spans = []
    for span in raw_spans or []:
        if isinstance(span, EvidenceSpan):
            spans.append(span)
            continue
        if not isinstance(span, dict):
            continue
        data = dict(span)
        data.setdefault("content_text", data.get("text", ""))
        data.setdefault("page_no", data.get("page_number"))
        allowed = {key: value for key, value in data.items() if key in EvidenceSpan.model_fields}
        try:
            spans.append(EvidenceSpan(**allowed))
        except Exception:
            continue
    return spans


def _coerce_concepts(raw_concepts):
    concepts = []
    for concept in raw_concepts or []:
        if isinstance(concept, dict):
            allowed = {key: value for key, value in concept.items() if key in PKGConcept.model_fields}
            try:
                concept = PKGConcept(**allowed)
            except Exception:
                continue
        concepts.append(concept)
    return concepts


def _needs_target_language(text: str, target_lang: str) -> bool:
    txt = str(text or "").strip()
    if not txt:
        return False
    ar_cnt = len(re.findall(r"[\u0600-\u06FF]", txt))
    en_cnt = len(re.findall(r"[A-Za-z]", txt))
    if target_lang == "ar":
        return en_cnt > ar_cnt and en_cnt >= 6
    if target_lang == "en":
        return ar_cnt > en_cnt and ar_cnt >= 4
    return False


def _align_text_to_language(text: str, target_lang: str, context_sample: str) -> str:
    txt = str(text or "").strip()
    if not txt or not _needs_target_language(txt, target_lang):
        return txt

    if target_lang == "ar":
        ar_phrases = [
            s.strip()
            for s in re.split(r"[.!؟\n]+", context_sample or "")
            if len(re.findall(r"[\u0600-\u06FF]", s)) >= 3
        ]
        if ar_phrases:
            return f"بناءً على المحتوى العربي المرفوع ({ar_phrases[0][:140]})، ما العبارة أو الفكرة الصحيحة الواردة فيه؟"
        return "بناءً على محتوى المحاضرة العربي المرفوع، اختر الإجابة الصحيحة."

    en_phrases = [
        s.strip()
        for s in re.split(r"[.!?\n]+", context_sample or "")
        if len(re.findall(r"[A-Za-z]", s)) >= 4
    ]
    if en_phrases:
        return f"Based on the uploaded lecture content ({en_phrases[0][:140]}), which statement is accurate?"
    return "Based on the uploaded lecture content, choose the correct answer."


def _enforce_quiz_language(payload: Dict[str, Any], target_lang: str, context_sample: str) -> Dict[str, Any]:
    if not isinstance(payload, dict) or target_lang not in ("ar", "en"):
        return payload

    mcqs_by_bloom = payload.get("mcqs_by_bloom") or {}
    for _, q_list in mcqs_by_bloom.items():
        if not isinstance(q_list, list):
            continue
        for q in q_list:
            if not isinstance(q, dict):
                continue
            if "question_text" in q:
                q["question_text"] = _align_text_to_language(q.get("question_text", ""), target_lang, context_sample)
            if "explanation" in q and _needs_target_language(q.get("explanation", ""), target_lang):
                q["explanation"] = (
                    "الإجابة مطابقة للنص العربي الوارد في المحاضرة."
                    if target_lang == "ar"
                    else "The answer matches the provided lecture content."
                )
            for opt in q.get("options") or []:
                if isinstance(opt, dict) and "text" in opt:
                    opt["text"] = _align_text_to_language(opt.get("text", ""), target_lang, context_sample)

    for eq in payload.get("essay_questions") or []:
        if isinstance(eq, dict):
            if "question_text" in eq:
                eq["question_text"] = _align_text_to_language(eq.get("question_text", ""), target_lang, context_sample)
            if "rubric_summary" in eq and _needs_target_language(eq.get("rubric_summary", ""), target_lang):
                eq["rubric_summary"] = (
                    "يُقيَّم الرد بناءً على دقة المعنى وارتباطه المباشر بمحتوى المحاضرة."
                    if target_lang == "ar"
                    else "Evaluated based on conceptual accuracy and alignment with the lecture."
                )

    return payload


@router.post("/generate-quiz")
def generate_quiz(req: QuizGenerationRequest):
    lecture_data = lecture_store.get(req.lecture_id)
    if not lecture_data:
        raise HTTPException(status_code=404, detail="Lecture not found in active session store.")

    concepts = _coerce_concepts(lecture_data.get("concepts", []))
    spans = _coerce_spans(lecture_data.get("spans", []))
    # Normalize ingestion payloads before passing them to generators.
    try:
        concepts = [
            _normalize_concept(c)
            for c in lecture_data.get("concepts", [])
        ]

        spans = [
            _normalize_span(span, req.lecture_id)
            for span in lecture_data.get("spans", [])
        ]
    except Exception as exc:
        logger.exception("PEDAGOGY INPUT NORMALIZATION FAILED")
        raise HTTPException(
            status_code=422,
            detail=f"Invalid lecture evidence or concepts: {exc}"
        )

    if concepts:
        target_concept = next(
            (c for c in concepts if c.concept_id == req.concept_id),
            concepts[0],
        )
    else:
        fallback_title = lecture_data.get("title") or "Natural Language Processing"
        target_concept = PKGConcept(
            concept_id=f"concept_{req.lecture_id}",
            course_id=lecture_data.get("course_id", "NLP_101"),
            name_en=fallback_title,
            name_ar=fallback_title,
            concept_type=ConceptType.DEFINITION,
        )

    content_sample_texts: List[str] = []
    for sp in spans:
        txt = getattr(sp, "content_text", None) or (sp.get("content_text") if isinstance(sp, dict) else "") or ""
        if txt:
            content_sample_texts.append(str(txt))
    if not content_sample_texts and isinstance(lecture_data, dict):
        for key in ("full_text", "text", "raw_markdown"):
            val = lecture_data.get(key)
            if val:
                content_sample_texts.append(str(val))

    combined_sample = "\n".join(content_sample_texts[:40]).strip()
    if not combined_sample and isinstance(lecture_data, dict):
        combined_sample = str(lecture_data.get("title") or "")

    ar_chars = len(re.findall(r"[\u0600-\u06FF]", combined_sample))
    en_chars = len(re.findall(r"[A-Za-z]", combined_sample))
    detected_lang = "ar" if ar_chars > en_chars else "en"

    try:
        try:
            assessment = pedagogy_coordinator.generate_assessment(
                concept=target_concept,
                evidence_spans=spans,
                include_essay=req.include_essay,
                questions_per_bloom_level=req.questions_per_bloom_level,
                language=detected_lang,
            )
        except TypeError:
            assessment = pedagogy_coordinator.generate_assessment(
                concept=target_concept,
                evidence_spans=spans,
                include_essay=req.include_essay,
                questions_per_bloom_level=req.questions_per_bloom_level,
            )
        payload = _enforce_quiz_language(
            assessment.model_dump(),
            target_lang=detected_lang,
            context_sample=combined_sample,
        )
        logger.info(
            "GENERATED_ASSESSMENT keys=%s bloom_counts=%s essay_count=%s lang=%s",
            list(payload.keys()),
            {k: len(v) for k, v in (payload.get("mcqs_by_bloom") or {}).items()},
            len(payload.get("essay_questions") or []),
            detected_lang,
        )
        return payload
    except Exception as e:
        logger.exception("GENERATE_QUIZ FAILED")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/submit-mcq")
def submit_mcq(req: MCQSubmissionRequest):
    try:
        feedback = pedagogy_coordinator.process_mcq_response(
            student_id=req.student_id,
            question=req.question,
            selected_option_id=req.selected_option_id,
        )
        return feedback.model_dump()
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/submit-essay")
def submit_essay(req: EssaySubmissionRequest):
    try:
        feedback = pedagogy_coordinator.process_essay_response(
            student_id=req.student_id,
            question=req.question,
            student_answer=req.student_answer,
        )
        return feedback.model_dump()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/dashboard/{student_id}")
def get_dashboard(student_id: str):
    try:
        dashboard = pedagogy_coordinator.get_student_dashboard(student_id)
        return dashboard.model_dump()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/due-reviews/{student_id}")
def get_due_reviews(student_id: str):
    try:
        due = pedagogy_coordinator.get_due_reviews(student_id)
        return [item.model_dump() for item in due]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/report/{student_id}")
def get_unified_report(student_id: str, lecture_id: Optional[str] = None):
    try:
        lecture_data = lecture_store.get(lecture_id) if lecture_id else None
        concepts = lecture_data.get("concepts") if lecture_data else None
        edges = lecture_data.get("edges") if lecture_data else None

        report = pedagogy_coordinator.get_unified_student_report(
            student_id=student_id,
            pkg_concepts=concepts,
            pkg_edges=edges,
        )
        return report.model_dump()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))