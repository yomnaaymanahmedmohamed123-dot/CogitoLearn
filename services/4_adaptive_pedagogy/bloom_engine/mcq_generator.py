"""
Bloom-Taxonomy Multiple Choice Question (MCQ) Generator.
Generates curriculum-grounded assessment items mapped across Bloom's Taxonomy
levels (Remember, Understand, Apply, Analyze, Evaluate) with Diagnostic Distractor
Mapping linking incorrect options to specific cognitive misconceptions.
"""

import json
import logging
import re
import uuid
from typing import List, Dict, Optional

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
    MCQOption,
    MCQQuestion,
)

logger = logging.getLogger(__name__)


def _loads_lenient(text: str):
    """Parse model JSON, tolerating raw control chars and invalid escapes."""
    text = re.sub(r"[\x00-\x1f]", " ", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        fixed = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', text)
        return json.loads(fixed)


def _detect_lang_from_context(concept: PKGConcept, evidence_spans: List[EvidenceSpan]) -> str:
    """Detect lecture language strictly from evidence spans first: 'ar' if Arabic > English, else 'en'."""
    span_texts = [
        str(getattr(s, "content_text", "") or "").strip()
        for s in (evidence_spans or [])[:12]
        if str(getattr(s, "content_text", "") or "").strip()
    ]
    joined = "\n".join(span_texts).strip()
    if not joined:
        joined = f"{getattr(concept, 'name_en', '')} {getattr(concept, 'name_ar', '')}".strip()

    ar_count = sum(1 for ch in joined if "\u0600" <= ch <= "\u06ff")
    en_count = sum(1 for ch in joined if "a" <= ch.lower() <= "z")
    return "ar" if ar_count > en_count else "en"


class MCQGenerator:
    """
    Generates diagnostically-mapped MCQ questions using Gemini models
    with deterministic fallback generation.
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
                logger.warning(f"Could not initialize Gemini model: {e}. Will use algorithmic generator.")

    def generate_mcq(
        self,
        concept: PKGConcept,
        evidence_spans: List[EvidenceSpan],
        bloom_level: BloomLevel,
        num_questions: int = 1,
        language: Optional[str] = None,
    ) -> List[MCQQuestion]:
        """
        Generates MCQ questions for a specified Bloom level and concept.
        """
        lang = (language or "").strip().lower()
        if lang not in ("en", "ar"):
            lang = _detect_lang_from_context(concept, evidence_spans)

        if self._model and evidence_spans:
            try:
                return self._generate_with_gemini(concept, evidence_spans, bloom_level, num_questions, lang=lang)
            except Exception as e:
                logger.warning(f"Gemini MCQ generation failed: {e}. Falling back to rule-based generation.")

        return self._generate_rule_based(concept, evidence_spans, bloom_level, num_questions, lang=lang)

    def generate_bloom_bank(
        self,
        concept: PKGConcept,
        evidence_spans: List[EvidenceSpan],
        questions_per_level: int = 1,
        language: Optional[str] = None,
    ) -> Dict[str, List[MCQQuestion]]:
        """
        Generates a comprehensive question bank spanning all 5 Bloom levels.
        """
        bank: Dict[str, List[MCQQuestion]] = {}
        for level in BloomLevel:
            bank[level.value] = self.generate_mcq(
                concept=concept,
                evidence_spans=evidence_spans,
                bloom_level=level,
                num_questions=questions_per_level,
                language=language,
            )
        return bank

    @staticmethod
    def _validate_mcq_data(data, num_questions):
        if not isinstance(data, list):
            raise ValueError("MCQ output must be a JSON list.")
        if len(data) != num_questions:
            raise ValueError("Incorrect number of generated questions.")
        for item in data:
            options = item.get("options")
            if not isinstance(options, list) or len(options) != 4:
                raise ValueError("Each MCQ must contain exactly 4 options.")
            correct = [o for o in options if o.get("is_correct") is True]
            if len(correct) != 1:
                raise ValueError("Each MCQ must have exactly one correct answer.")
            for option in options:
                if not option.get("text", "").strip():
                    raise ValueError("Empty MCQ option.")
                if option.get("is_correct") is False:
                    if not option.get("misconception_id"):
                        raise ValueError("Missing misconception ID.")
                    if not option.get("misconception_explanation"):
                        raise ValueError("Missing misconception explanation.")
        return data

    def _generate_with_gemini(
        self,
        concept: PKGConcept,
        evidence_spans: List[EvidenceSpan],
        bloom_level: BloomLevel,
        num_questions: int,
        lang: str = "en",
    ) -> List[MCQQuestion]:
        """
        Uses Gemini to generate strictly structured MCQs in the lecture's language.
        """
        evidence_text = "\n".join([f"[{s.span_id}]: {s.content_text}" for s in evidence_spans[:5]])
        target_lang_name = "Arabic" if lang == "ar" else "English"
        prompt = f"""
You are an expert university professor creating diagnostic multiple-choice questions for a technical course.
Generate exactly {num_questions} MCQ question(s) at Bloom's Taxonomy level '{bloom_level.value}'.
ALL output text (stem, options, explanation, misconception_explanation) MUST be written in {target_lang_name}.

Target Concept:
- Name (English): {concept.name_en}
- Name (Arabic): {concept.name_ar}
- Type: {concept.concept_type.value}

Grounding Evidence from Lecture:
{evidence_text}

Requirements:
1. The question must strictly test the concept at the '{bloom_level.value}' level in {target_lang_name}.
2. Provide exactly 4 options. Exactly ONE option must be correct (is_correct: true).
3. Every INCORRECT option (distractor) MUST have a specific diagnostic misconception_id (e.g., 'MISC_CONFLATION', 'MISC_OVERSIMPLIFICATION', 'MISC_INVERSE_LOGIC') and an explanation in {target_lang_name}.
4. Output MUST be a valid JSON array of objects with the following schema:
[
  {{
    "stem": "Question text in {target_lang_name}",
    "explanation": "Detailed explanation of correct answer in {target_lang_name}",
    "options": [
      {{"option_id": "opt_a", "text": "...", "is_correct": true, "misconception_id": null, "misconception_explanation": null}},
      {{"option_id": "opt_b", "text": "...", "is_correct": false, "misconception_id": "MISC_1", "misconception_explanation": "..."}},
      {{"option_id": "opt_c", "text": "...", "is_correct": false, "misconception_id": "MISC_2", "misconception_explanation": "..."}},
      {{"option_id": "opt_d", "text": "...", "is_correct": false, "misconception_id": "MISC_3", "misconception_explanation": "..."}}
    ]
  }}
]
Do not include any markdown fences or preamble, output ONLY the raw JSON.
"""
        response = self._model.generate_content(prompt)
        text = response.text.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(lines[1:-1])

        data = _loads_lenient(text)
        data = self._validate_mcq_data(data, num_questions)
        span_ids = [s.span_id for s in evidence_spans]

        questions = []
        for item in data:
            options = [
                MCQOption(
                    option_id=opt.get("option_id", str(uuid.uuid4())[:8]),
                    text=opt["text"],
                    is_correct=bool(opt.get("is_correct", False)),
                    misconception_id=opt.get("misconception_id"),
                    misconception_explanation=opt.get("misconception_explanation"),
                )
                for opt in item["options"]
            ]
            questions.append(
                MCQQuestion(
                    item_id=str(uuid.uuid4()),
                    concept_id=concept.concept_id,
                    stem=item["stem"],
                    bloom_level=bloom_level,
                    options=options,
                    explanation=item.get("explanation", ""),
                    grounding_span_ids=span_ids,
                )
            )
        return questions

    def _generate_rule_based(
        self,
        concept: PKGConcept,
        evidence_spans: List[EvidenceSpan],
        bloom_level: BloomLevel,
        num_questions: int,
        lang: str = "en",
    ) -> List[MCQQuestion]:
        """
        Deterministic, rule-based MCQ generator in English or Arabic matching the lecture language.
        """
        span_ids = [s.span_id for s in evidence_spans]
        c_en = (concept.name_en or concept.name_ar or "Core Lecture Topic").strip()
        c_ar = (concept.name_ar or concept.name_en or "مفهوم المحاضرة").strip()

        evidence_excerpt = ""
        for s in (evidence_spans or [])[:2]:
            clean_s = " ".join(str(getattr(s, "content_text", "") or "").split()).strip()
            if clean_s:
                evidence_excerpt = clean_s[:180]
                break

        if lang == "en":
            bloom_stems_en = {
                BloomLevel.REMEMBER: (
                    f"According to the lecture, what best defines '{c_en}'?",
                    f"A structured mechanism related to {c_en} that processes or represents lecture information accurately.",
                ),
                BloomLevel.UNDERSTAND: (
                    f"How does '{c_en}' contribute to understanding or processing in this lecture?",
                    f"It organizes key principles and reduces ambiguity in {c_en} based on the lecture context.",
                ),
                BloomLevel.APPLY: (
                    f"When applying '{c_en}' to a practical problem from the lecture, what is the expected outcome?",
                    f"Consistent, evidence-aligned results that follow the rules and definitions of {c_en}.",
                ),
                BloomLevel.ANALYZE: (
                    f"What is a key analytical distinction of '{c_en}' compared to unstructured or incorrect approaches?",
                    f"It isolates core relationships and supports systematic verification grounded in lecture evidence.",
                ),
                BloomLevel.EVALUATE: (
                    f"Which criterion is most appropriate for evaluating how effectively '{c_en}' is applied?",
                    f"Accuracy, logical consistency, and alignment with the lecture evidence for {c_en}.",
                ),
            }
            stem_text, correct_ans = bloom_stems_en.get(
                bloom_level,
                (f"Select the most accurate statement regarding {c_en}:", f"A statement accurately reflecting {c_en} from the lecture."),
            )
            if evidence_excerpt and bloom_level in (BloomLevel.REMEMBER, BloomLevel.UNDERSTAND):
                correct_ans = f"{correct_ans} (Evidence: {evidence_excerpt})"

            questions: List[MCQQuestion] = []
            for i in range(num_questions):
                options = [
                    MCQOption(
                        option_id=f"opt_correct_{i}",
                        text=correct_ans,
                        is_correct=True,
                        misconception_id=None,
                        misconception_explanation=None,
                    ),
                    MCQOption(
                        option_id=f"opt_distractor_1_{i}",
                        text=f"It is a purely cosmetic label with no functional role in {c_en}.",
                        is_correct=False,
                        misconception_id="MISC_SUPERFICIAL_REDUCTION",
                        misconception_explanation=f"Confusing the core role of {c_en} with an incidental detail.",
                    ),
                    MCQOption(
                        option_id=f"opt_distractor_2_{i}",
                        text=f"It relies solely on random guessing without any technical rules or evidence.",
                        is_correct=False,
                        misconception_id="MISC_STOCHASTIC_CONFUSION",
                        misconception_explanation=f"Assuming {c_en} works randomly rather than following structured principles.",
                    ),
                    MCQOption(
                        option_id=f"opt_distractor_3_{i}",
                        text=f"It produces identical outputs regardless of inputs, conditions, or system state.",
                        is_correct=False,
                        misconception_id="MISC_INVARIANCE_FALLACY",
                        misconception_explanation=f"Assuming unconditional invariance in {c_en} across changing conditions.",
                    ),
                ]
                questions.append(
                    MCQQuestion(
                        item_id=str(uuid.uuid4()),
                        concept_id=concept.concept_id,
                        stem=stem_text,
                        bloom_level=bloom_level,
                        options=options,
                        explanation=f"The correct option reflects the role of {c_en} at the {bloom_level.value} level.",
                        grounding_span_ids=span_ids,
                    )
                )
            return questions

        bloom_stems_ar = {
            BloomLevel.REMEMBER: (
                f"ما هو التعريف العلمي الدقيق لمفهوم '{c_ar}' استناداً للمحاضرة؟",
                f"آلية منظمة تمثل {c_ar} وتعمل على ضبط ومعالجة البيانات بدقة وفق محتوى المحاضرة.",
            ),
            BloomLevel.UNDERSTAND: (
                f"كيف يُفسر دور '{c_ar}' في فهم ومعالجة المعلومات داخل المحاضرة؟",
                f"يعمل على ربط المفاهيم وتقليل الالتباس في {c_ar} استناداً إلى سياق المحاضرة.",
            ),
            BloomLevel.APPLY: (
                f"عند تطبيق '{c_ar}' على مسألة عملية من المحاضرة، ما الناتج المتوقع؟",
                f"نتائج متسقة ومستندة إلى قواعد وأسس {c_ar} كما وردت في المحاضرة.",
            ),
            BloomLevel.ANALYZE: (
                f"ما وجه الاختلاف التحليلي بين '{c_ar}' والأساليب غير المنظمة أو الخاطئة؟",
                f"القدرة على تحليل العناصر والعلاقات وتقديم تحقق مبني على أدلة المحاضرة.",
            ),
            BloomLevel.EVALUATE: (
                f"ما المعيار الأنسب لتقييم كفاءة تطبيق '{c_ar}'؟",
                f"قياس الدقة والاتساق المنطقي وتوافق التطبيق مع محتوى {c_ar} في المحاضرة.",
            ),
        }
        stem_text, correct_ans = bloom_stems_ar.get(
            bloom_level,
            (f"اختر العبارة الصحيحة بخصوص {c_ar}:", f"العبارة التي تمثل {c_ar} بدقة وفق المحاضرة."),
        )
        if evidence_excerpt and bloom_level in (BloomLevel.REMEMBER, BloomLevel.UNDERSTAND):
            correct_ans = f"{correct_ans} (من المحاضرة: {evidence_excerpt})"

        questions = []
        for i in range(num_questions):
            options = [
                MCQOption(
                    option_id=f"opt_correct_{i}",
                    text=correct_ans,
                    is_correct=True,
                    misconception_id=None,
                    misconception_explanation=None,
                ),
                MCQOption(
                    option_id=f"opt_distractor_1_{i}",
                    text=f"إنه مجرد إجراء شكلي لا يؤثر على الأداء أو النتائج في {c_ar}.",
                    is_correct=False,
                    misconception_id="MISC_SUPERFICIAL_REDUCTION",
                    misconception_explanation=f"الخلط بين الدور الجوهري لـ {c_ar} وبين تفاصيل شكلية.",
                ),
                MCQOption(
                    option_id=f"opt_distractor_2_{i}",
                    text=f"يُطبق حصراً بشكل عشوائي دون أي قواعد أو أدلة من المحاضرة.",
                    is_correct=False,
                    misconception_id="MISC_STOCHASTIC_CONFUSION",
                    misconception_explanation=f"افتراض العشوائية وإغفال الأسس العلمية لـ {c_ar}.",
                ),
                MCQOption(
                    option_id=f"opt_distractor_3_{i}",
                    text=f"يعطي نتائج متطابقة تماماً بغض النظر عن المدخلات أو ظروف التشغيل.",
                    is_correct=False,
                    misconception_id="MISC_INVARIANCE_FALLACY",
                    misconception_explanation=f"افتراض ثبات مطلق لـ {c_ar} دون اعتبار لاختلاف المدخلات والحالات.",
                ),
            ]
            questions.append(
                MCQQuestion(
                    item_id=str(uuid.uuid4()),
                    concept_id=concept.concept_id,
                    stem=stem_text,
                    bloom_level=bloom_level,
                    options=options,
                    explanation=f"الإجابة الصحيحة تمثل الفهم السليم لـ {c_ar} وفق مستوى {bloom_level.value}.",
                    grounding_span_ids=span_ids,
                )
            )
        return questions