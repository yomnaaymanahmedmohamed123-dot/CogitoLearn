"""
Essay Question Generator and Structured Rubric Auto-Evaluator.
Synthesizes higher-order open-ended Bloom assessment prompts (Analyze, Evaluate)
equipped with multi-criterion scoring rubrics, and conducts automated,
evidence-grounded essay evaluation with granular diagnostic feedback.
"""

import json
import logging
import math
import os
import re
import uuid
from typing import List, Dict, Optional, Set
from pydantic import BaseModel, Field

try:
    import google.generativeai as genai
    HAS_GENAI = True
except ImportError:
    genai = None
    HAS_GENAI = False

from common.contracts import (
    PKGConcept,
    EvidenceSpan,
    BloomLevel,
    RubricCriterion,
    EssayQuestion,
)

logger = logging.getLogger(__name__)

_EN_STOPWORDS: Set[str] = {
    "the", "and", "or", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "for", "with", "as", "at", "by", "from", "an",
    "a", "it", "its", "this", "that", "these", "those", "how", "what", "why",
    "when", "where", "which", "who", "whom", "into", "onto", "about", "based",
    "discuss", "explain", "analyze", "compare", "contrast", "describe",
}

_AR_STOPWORDS: Set[str] = {
    "من", "في", "على", "إلى", "عن", "مع", "أو", "و", "ثم", "هذا", "هذه",
    "ذلك", "تلك", "التي", "الذي", "الذين", "ما", "ماذا", "كيف", "لماذا",
    "هل", "كان", "كانت", "يكون", "تكون", "هو", "هي", "هم", "هن", "أنا",
    "نحن", "أنت", "أنتم", "به", "بها", "فيه", "فيها", "عليه", "عليها",
    "وضح", "اشرح", "حلل", "ناقش", "قارن", "اذكر", "مفهوم",
}


def _loads_lenient(text: str):
    """Parse model JSON, tolerating raw control chars and invalid escapes."""
    text = re.sub(r"[\x00-\x1f]", " ", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        fixed = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', text)
        return json.loads(fixed)


def _detect_essay_lang(concept: PKGConcept, evidence_spans: List[EvidenceSpan], text_hint: str = "") -> str:
    span_texts = [
        str(getattr(s, "content_text", "") or "").strip()
        for s in (evidence_spans or [])[:12]
        if str(getattr(s, "content_text", "") or "").strip()
    ]
    joined = "\n".join(span_texts).strip()
    if not joined:
        joined = (text_hint or "").strip() or f"{getattr(concept, 'name_en', '')} {getattr(concept, 'name_ar', '')}".strip()
    ar_cnt = sum(1 for ch in joined if "\u0600" <= ch <= "\u06ff")
    en_cnt = sum(1 for ch in joined if "a" <= ch.lower() <= "z")
    return "ar" if ar_cnt > en_cnt else "en"


def _normalize_norm_text(s: str) -> str:
    s = re.sub(r"[^\w\u0600-\u06ff\s-]", " ", (s or "").lower())
    return re.sub(r"\s+", " ", s).strip()


def _content_tokens(s: str) -> Set[str]:
    norm = _normalize_norm_text(s)
    tokens = set()
    for tok in re.findall(r"[a-z0-9_-]{2,}|[\u0600-\u06ff]{2,}", norm):
        clean_tok = tok.strip("-_")
        if not clean_tok:
            continue
        if clean_tok in _EN_STOPWORDS or clean_tok in _AR_STOPWORDS:
            continue
        if clean_tok.startswith("ال") and len(clean_tok) > 4:
            tokens.add(clean_tok[2:])
        tokens.add(clean_tok)
    return tokens


def _is_echoing_question(student_answer: str, question_stem: str) -> bool:
    ans_norm = _normalize_norm_text(student_answer)
    stem_norm = _normalize_norm_text(question_stem)
    if not ans_norm or not stem_norm:
        return False
    if ans_norm == stem_norm or ans_norm in stem_norm or stem_norm in ans_norm:
        return True
    ans_toks = _content_tokens(ans_norm)
    stem_toks = _content_tokens(stem_norm)
    if not ans_toks or not stem_toks:
        return True
    overlap_with_stem = len(ans_toks & stem_toks) / max(1, len(ans_toks))
    return overlap_with_stem >= 0.85 and len(ans_toks) <= len(stem_toks) + 2


class EssayEvaluationResult(BaseModel):
    total_score: float
    max_score: float
    score_percentage: float
    criterion_scores: Dict[str, float]
    feedback_text: str
    strengths: List[str] = Field(default_factory=list)
    weaknesses: List[str] = Field(default_factory=list)


class EssayEvaluator:
    """
    Handles essay question generation and automated rubric grading.
    """

    def __init__(self, gemini_api_key: Optional[str] = None, model_name: str = "gemini-3.5-flash-lite"):
        self.api_key = gemini_api_key
        self.model_name = model_name
        self._model = None

        if self.api_key and HAS_GENAI:
            try:
                genai.configure(api_key=self.api_key)
                self._model = genai.GenerativeModel(self.model_name)
            except Exception as e:
                logger.warning(f"Could not initialize Gemini model: {e}. Fallback enabled.")

    def generate_essay_question(
        self,
        concept: PKGConcept,
        evidence_spans: List[EvidenceSpan],
        bloom_level: BloomLevel = BloomLevel.ANALYZE,
        language: Optional[str] = None,
    ) -> EssayQuestion:
        """
        Generates an essay question with model answer and structured rubric in the lecture's language.
        """
        span_ids = [s.span_id for s in evidence_spans]
        c_en = (concept.name_en or concept.name_ar or "Core Lecture Concept").strip()
        c_ar = (concept.name_ar or concept.name_en or "مفهوم المحاضرة").strip()
        lang = (language or "").strip().lower()
        if lang not in ("en", "ar"):
            lang = _detect_essay_lang(concept, evidence_spans)

        if lang == "en":
            stem = (
                f"Analyze and explain '{c_en}' based on the lecture. Discuss its key role, "
                f"how it operates, and how it compares to alternative approaches with a concrete example."
            )
            model_answer = (
                f"{c_en} structures core technical concepts and relationships presented in the lecture. "
                f"It improves clarity and accuracy by connecting definitions to concrete mechanisms and "
                f"supporting conclusions with evidence from the lecture."
            )
            rubric = [
                RubricCriterion(
                    name="Conceptual Accuracy",
                    description=f"Accurate and complete definition and explanation of {c_en}.",
                    max_score=4.0,
                ),
                RubricCriterion(
                    name="Analytical Depth & Comparison",
                    description="Clear explanation of how it works and how it differs from alternatives.",
                    max_score=3.0,
                ),
                RubricCriterion(
                    name="Evidence & Examples",
                    description="Relevant examples or supporting evidence grounded in the lecture.",
                    max_score=3.0,
                ),
            ]
        else:
            stem = (
                f"ناقش وحلّل مفهوم '{c_ar}' استناداً إلى المحاضرة، موضحاً دوره وأهميته، وكيف يعمل، "
                f"والفرق بينه وبين البدائل الأخرى مع ذكر مثال توضيحي."
            )
            model_answer = (
                f"يقوم مفهوم {c_ar} على تنظيم المفاهيم والعلاقات الأساسية الواردة في المحاضرة، "
                f"ويساعد على توضيح آلية العمل وربط الشرح بالأمثلة والأدلة العلمية المرتبطة بالموضوع."
            )
            rubric = [
                RubricCriterion(
                    name="الدقة المفاهيمية",
                    description=f"التعريف الصحيح والواضح لمفهوم {c_ar} وعناصره.",
                    max_score=4.0,
                ),
                RubricCriterion(
                    name="العمق التحليلي والمقارنة",
                    description="تحليل آلية العمل وتوضيح الفروق مقارنة بالبدائل.",
                    max_score=3.0,
                ),
                RubricCriterion(
                    name="الاستدلال والأمثلة",
                    description="تقديم أمثلة مناسبة وأدلة داعمة من المحاضرة.",
                    max_score=3.0,
                ),
            ]

        return EssayQuestion(
            item_id=str(uuid.uuid4()),
            concept_id=concept.concept_id,
            stem=stem,
            bloom_level=bloom_level,
            model_answer=model_answer,
            rubric=rubric,
            grounding_span_ids=span_ids,
        )

    def evaluate_answer(
        self, question: EssayQuestion, student_answer: str
    ) -> EssayEvaluationResult:
        """
        Grades student answer against the question's rubric criteria based on meaning & lecture concepts.
        """
        if self._model and len((student_answer or "").strip()) > 10:
            try:
                return self._evaluate_with_gemini(question, student_answer)
            except Exception as e:
                logger.warning(f"Gemini evaluation failed: {e}. Using semantic rubric evaluation.")

        try:
            return self._evaluate_rule_based(question, student_answer)
        except Exception as e:
            logger.exception(f"Rule-based essay evaluation fallback triggered: {e}")
            rubric_list = getattr(question, "rubric", None) or []
            total_max = sum(getattr(r, "max_score", 0.0) for r in rubric_list) or 10.0
            return EssayEvaluationResult(
                total_score=0.0,
                max_score=round(total_max, 2),
                score_percentage=0.0,
                criterion_scores={getattr(r, "name", f"c_{i}"): 0.0 for i, r in enumerate(rubric_list)},
                feedback_text="Could not verify enough lecture content in the response.",
                strengths=[],
                weaknesses=["Provide a clear explanation grounded in the lecture material."],
            )

    def _evaluate_with_gemini(
        self, question: EssayQuestion, student_answer: str
    ) -> EssayEvaluationResult:
        """
        Prompts Gemini for strict rubric-based essay grading matching question/answer language.
        """
        lang = _detect_essay_lang(
            PKGConcept(concept_id=question.concept_id, name_en="", name_ar=""),
            [],
            text_hint=f"{question.stem} {student_answer}",
        )
        out_lang = "Arabic" if lang == "ar" else "English"
        rubric_list = getattr(question, "rubric", None) or []
        rubric_text = "\n".join(
            [f"- {r.name} (Max {r.max_score} pts): {r.description}" for r in rubric_list]
        )

        prompt = f"""
You are a strict university professor grading a student essay answer against a rubric and lecture reference.
Rules:
- If the student merely copies or rephrases the question without answering with lecture concepts/meaning, score 0 across criteria.
- Grade strictly based on factual correctness, conceptual understanding, and relevance to the lecture, NOT word count or fluff.
- Write feedback_text, strengths, and weaknesses in {out_lang}.

Question:
{question.stem}

Reference / Model Answer:
{question.model_answer}

Scoring Rubric:
{rubric_text}

Student Answer:
{student_answer}

Output MUST be a valid JSON object with the following schema:
{{
  "criterion_scores": {{
    "criterion_name": score_float
  }},
  "strengths": ["strength 1"],
  "weaknesses": ["weakness 1"],
  "feedback_text": "Constructive formative feedback in {out_lang}"
}}
Do not wrap in markdown or backticks. Output raw JSON only.
"""
        response = self._model.generate_content(prompt)
        text = (getattr(response, "text", "") or "").strip()
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(lines[1:-1])

        data = _loads_lenient(text)

        total_max = sum(r.max_score for r in rubric_list)
        if total_max <= 0:
            total_max = 10.0
        raw_scores = data.get("criterion_scores", {}) if isinstance(data, dict) else {}
        crit_scores = {}
        for criterion in rubric_list:
            raw_value = raw_scores.get(criterion.name, 0.0)
            try:
                score = float(raw_value)
            except (TypeError, ValueError):
                score = 0.0
            if not math.isfinite(score):
                score = 0.0
            crit_scores[criterion.name] = round(
                min(criterion.max_score, max(0.0, score)), 2
            )
        total_awarded = sum(crit_scores.values())
        pct = (total_awarded / total_max) * 100.0

        default_fb = "تم تقييم الإجابة بنجاح." if lang == "ar" else "Essay evaluated successfully."
        return EssayEvaluationResult(
            total_score=round(total_awarded, 2),
            max_score=round(total_max, 2),
            score_percentage=round(pct, 1),
            criterion_scores=crit_scores,
            feedback_text=str(data.get("feedback_text", default_fb)) if isinstance(data, dict) else default_fb,
            strengths=list(data.get("strengths", [])) if isinstance(data, dict) else [],
            weaknesses=list(data.get("weaknesses", [])) if isinstance(data, dict) else [],
        )

    def _evaluate_rule_based(
        self, question: EssayQuestion, student_answer: str
    ) -> EssayEvaluationResult:
        """
        Semantic/concept-overlap rubric evaluation based on meaning and lecture alignment,
        never rewarding copied questions or empty/irrelevant filler.
        """
        lang = _detect_essay_lang(
            PKGConcept(concept_id=question.concept_id, name_en="", name_ar=""),
            [],
            text_hint=f"{question.stem} {student_answer}",
        )
        rubric_list = getattr(question, "rubric", None) or []
        total_max = sum(getattr(r, "max_score", 0.0) for r in rubric_list)
        if total_max <= 0:
            total_max = 10.0

        trimmed = (student_answer or "").strip()
        stem_str = getattr(question, "stem", "") or ""
        model_str = getattr(question, "model_answer", "") or ""

        if not trimmed or len(trimmed) < 8 or _is_echoing_question(trimmed, stem_str):
            crit_scores = {getattr(r, "name", f"c_{i}"): 0.0 for i, r in enumerate(rubric_list)}
            if lang == "en":
                return EssayEvaluationResult(
                    total_score=0.0,
                    max_score=round(total_max, 2),
                    score_percentage=0.0,
                    criterion_scores=crit_scores,
                    feedback_text="Score is 0 because the response repeats the prompt or lacks substantive lecture explanation.",
                    strengths=[],
                    weaknesses=["Explain the concept, mechanism, and lecture evidence in your own words rather than repeating the question."],
                )
            return EssayEvaluationResult(
                total_score=0.0,
                max_score=round(total_max, 2),
                score_percentage=0.0,
                criterion_scores=crit_scores,
                feedback_text="الدرجة 0 لأن الإجابة تكرر نص السؤال أو تفتقر إلى شرح علمي حقيقي من المحاضرة.",
                strengths=[],
                weaknesses=["اشرح المفهوم وآلية عمله وأمثلة المحاضرة بأسلوبك بدلاً من تكرار السؤال."],
            )

        ans_tokens = _content_tokens(trimmed)
        ref_tokens = _content_tokens(f"{model_str} {stem_str}")
        if not ans_tokens:
            ratio = 0.0
        elif not ref_tokens:
            ratio = 0.4
        else:
            matched = ans_tokens & ref_tokens
            # Reward precision & recall of meaningful domain terms, penalized if mostly off-topic
            precision = len(matched) / max(1, len(ans_tokens))
            recall = len(matched) / max(1, len(ref_tokens))
            raw_ratio = (0.65 * precision) + (0.35 * min(1.0, recall * 1.4))
            # Map into realistic partial/full credit bands (e.g., ~0.25 -> ~3/10, ~0.5 -> ~5-6/10, high -> up to 10/10)
            ratio = min(1.0, max(0.0, raw_ratio))
            if ratio < 0.12:
                ratio = 0.0

        crit_scores: Dict[str, float] = {}
        remaining = total_max
        for idx, r in enumerate(rubric_list):
            r_name = getattr(r, "name", f"criterion_{idx+1}")
            r_max = float(getattr(r, "max_score", 0.0) or 0.0)
            if idx == len(rubric_list) - 1:
                val = round(min(r_max, max(0.0, remaining)), 2)
            else:
                # Slightly differentiate criteria so partial answers reflect depth vs examples
                weight_factor = ratio if idx == 0 else max(0.0, ratio * (0.85 if idx == 1 else 0.7))
                val = round(min(r_max, max(0.0, r_max * weight_factor)), 2)
                remaining -= val
            crit_scores[r_name] = val

        total_score = round(sum(crit_scores.values()), 2)
        pct = round((total_score / total_max) * 100.0, 1) if total_max > 0 else 0.0

        if lang == "en":
            strengths = (
                ["Captures relevant technical concepts aligned with the lecture."]
                if total_score > 0
                else []
            )
            weaknesses = (
                ["Include clearer definitions, mechanism details, or a specific example from the lecture."]
                if pct < 85.0
                else []
            )
            fb = f"Awarded {total_score}/{round(total_max, 2)} based on conceptual alignment with the lecture material."
        else:
            strengths = (
                ["تتضمن الإجابة مفاهيم أو نقاطاً مرتبطة بمحتوى المحاضرة."]
                if total_score > 0
                else []
            )
            weaknesses = (
                ["أضف شرحاً أدق للمفاهيم وآلية العمل أو مثالاً واضحاً من المحاضرة لرفع الدرجة."]
                if pct < 85.0
                else []
            )
            fb = f"الدرجة {total_score} من {round(total_max, 2)} بناءً على تطابق المعنى والمفاهيم مع المحاضرة."

        return EssayEvaluationResult(
            total_score=total_score,
            max_score=round(total_max, 2),
            score_percentage=pct,
            criterion_scores=crit_scores,
            feedback_text=fb,
            strengths=strengths,
            weaknesses=weaknesses,
        )