import re
import traceback
from typing import Any, Dict, List
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from api_routes.services_registry import lecture_store, rag_engine, MissingAPIKeyError

router = APIRouter(prefix="/rag", tags=["RAG & Verification"])
response_cache: Dict[str, Dict[str, Any]] = {}

PART_PROMPT = """Summarize the following lecture excerpt into clear, structured points in {lang_name}.
Use ONLY the excerpt. Keep key definitions, main concepts, steps, and key takeaways.
Write every word strictly in {lang_name}. Do not use markdown asterisks (**).

Excerpt:
{content}

Summary points:"""

FINAL_PROMPT = """You are an AI Academic Tutor.
Combine the partial summaries below into ONE clear, well-organized lecture summary in {lang_name}.
Organize with a clear title, sequential numbered main sections (1., 2., 3., ...), and concise bullet points (- ...) under each section.
Do NOT repeat "1." on every item.
Use ONLY the provided content and write every word strictly in {lang_name}. Do not use markdown asterisks (**).

Student request: {question}

Partial summaries:
{partials}

Final summary:"""


class ChatRequest(BaseModel):
    question: str
    lecture_id: str = "default"


_SUMMARY_NOISE_PREFIXES = (
    "you are an ai academic tutor",
    "combine the partial summaries",
    "use only the partial summaries",
    "use only the provided content",
    "reply in the same language",
    "organize with a clear title",
    "do not repeat",
    "write every word",
    "write all output strictly",
    "here is the comprehensive, structured summary",
    "student request:",
    "partial summaries:",
    "final summary:",
    "summary points:",
    "summarize the following lecture excerpt",
    "use only the excerpt",
    "excerpt:",
    "bullet points:",
    "lecture summary (offline extractive mode)",
    "---section---",
    "---slide---",
)


def _detect_text_language(texts: List[str]) -> str:
    joined = "\n".join(str(t or "") for t in (texts or [])[:50])
    ar_cnt = len(re.findall(r"[\u0600-\u06FF]", joined))
    en_cnt = len(re.findall(r"[A-Za-z]", joined))
    return "ar" if ar_cnt > en_cnt else "en"


def _build_strict_language_summary(texts: List[str], lang_code: str, question: str) -> str:
    lang_name = "Arabic" if lang_code == "ar" else "English"
    joined_clean = " ".join(str(t or "").strip() for t in texts if str(t or "").strip())

    # Try LLM map-reduce first when available
    try:
        batches: List[str] = []
        cur = ""
        for text in texts:
            t = str(text or "").strip()
            if not t:
                continue
            if cur and len(cur) + len(t) > 4500:
                batches.append(cur)
                cur = ""
            cur = f"{cur} {t}".strip() if cur else t
        if cur:
            batches.append(cur)

        partials = [
            rag_engine.llm.call_llm(
                PART_PROMPT.format(content=batch, lang_name=lang_name),
                max_tokens=450,
            )
            for batch in batches
        ]
        cleaned_partials = [
            _clean_summary_text(p, lang_code=lang_code, max_lines=16)
            for p in partials
            if p and _detect_text_language([p]) == lang_code
        ]
        cleaned_partials = [p for p in cleaned_partials if p]
        if cleaned_partials:
            final_raw = rag_engine.llm.call_llm(
                FINAL_PROMPT.format(
                    question=question,
                    partials="\n\n".join(cleaned_partials),
                    lang_name=lang_name,
                ),
                max_tokens=1200,
            )
            cleaned_final = _clean_summary_text(final_raw, lang_code=lang_code, max_lines=55)
            if cleaned_final and _detect_text_language([cleaned_final]) == lang_code:
                return cleaned_final
    except Exception:
        pass

    # Deterministic mono-lingual summary when offline or when LLM output isn't in target language
    sentences = [
        s.strip()
        for s in re.split(r"[.!؟\n]+", joined_clean)
        if len(s.strip()) >= 8
    ]
    if lang_code == "ar":
        ar_sents = [s for s in sentences if len(re.findall(r"[\u0600-\u06FF]", s)) >= 3]
        lines = ["ملخص المحاضرة الشامل: الأفكار والمفاهيم الرئيسية", "\n1. المحور الرئيسي ومحتوى المحاضرة"]
        if ar_sents:
            for item in ar_sents[:10]:
                lines.append(f"- {item}")
        elif joined_clean:
            lines.append(f"- المحتوى المستخرج: {joined_clean[:400]}")
        else:
            lines.append("- لا يوجد نص عربي كافٍ في المحاضرة للتلخيص.")
        return "\n".join(lines).strip()

    en_sents = [s for s in sentences if len(re.findall(r"[A-Za-z]", s)) >= 4]
    lines = ["Comprehensive Lecture Summary: Core Concepts and Key Takeaways", "\n1. Main Topic and Lecture Overview"]
    if en_sents:
        for item in en_sents[:10]:
            lines.append(f"- {item}")
    elif joined_clean:
        lines.append(f"- Extracted content: {joined_clean[:400]}")
    else:
        lines.append("- No English lecture content available to summarize.")
    return "\n".join(lines).strip()


def _clean_summary_text(raw_text: str, lang_code: str = "en", max_lines: int = 55) -> str:
    if not raw_text:
        return ""

    raw_lines = [ln.replace("**", "").strip() for ln in str(raw_text).splitlines()]
    lines_out: List[str] = []
    seen = set()
    section_num = 0
    has_title = False

    title_line = (
        "ملخص المحاضرة الشامل: المفاهيم والأفكار الرئيسية"
        if lang_code == "ar"
        else "Comprehensive Lecture Summary: Core Concepts and Key Takeaways"
    )

    for ln in raw_lines:
        if not ln:
            continue
        low = ln.lower()
        if low.startswith(_SUMMARY_NOISE_PREFIXES):
            continue

        m_num = re.match(r"^(\d+)[\.)]\s+(.+)$", ln)
        m_md = re.match(r"^#{1,4}\s+(.+)$", ln)
        is_sub_bullet = ln.startswith(("  -", "   -", "  •", "   •", "  *", "   *"))

        if m_num or m_md:
            heading_txt = (m_num.group(2) if m_num else m_md.group(1)).strip()
            norm_h = re.sub(r"\s+", " ", heading_txt.lower())
            if norm_h in seen:
                continue
            seen.add(norm_h)
            section_num += 1
            if not has_title:
                lines_out.append(title_line)
                has_title = True
            lines_out.append(f"\n{section_num}. {heading_txt}")
            continue

        cleaned = ln.lstrip("-•* ").strip()
        if not cleaned:
            continue
        norm_c = re.sub(r"\s+", " ", cleaned.lower())
        if norm_c in seen:
            continue
        seen.add(norm_c)

        if not has_title:
            lines_out.append(title_line)
            has_title = True
            section_num += 1
            lines_out.append(f"\n{section_num}. {cleaned}")
            continue

        if section_num == 0:
            section_num = 1
            lines_out.append(f"\n{section_num}. {cleaned}")
        elif is_sub_bullet:
            lines_out.append(f"  - {cleaned}")
        else:
            lines_out.append(f"- {cleaned}")

        if len(lines_out) >= max_lines:
            break

    return "\n".join(lines_out).strip()


def _summarize_texts_map_reduce(texts: List[str], question: str, batch_chars: int = 4500) -> str:
    lang_code = _detect_text_language(texts)
    return _build_strict_language_summary(texts, lang_code=lang_code, question=question)


@router.post("/chat")
def chat_with_lecture(req: ChatRequest) -> Dict[str, Any]:
    cache_key = f"{req.lecture_id}:{req.question.strip().lower()}"
    if cache_key in response_cache:
        return {**response_cache[cache_key], "cached": True}

    try:
        if hasattr(rag_engine, "answer_query"):
            result = rag_engine.answer_query(question=req.question, lecture_id=req.lecture_id)
        else:
            result = rag_engine.ask(question=req.question)

        if result.get("verified") is True:
            response_cache[cache_key] = result
        return {**result, "cached": False}
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/summarize")
def summarize_lecture(lecture_id: str = "default") -> Dict[str, Any]:
    cache_key = f"summary:{lecture_id}"
    if cache_key in response_cache:
        return {**response_cache[cache_key], "cached": True}

    try:
        lec = lecture_store.get(lecture_id, {})
        full_text = lec.get("full_text", "")
        source_texts = (
            [full_text]
            if full_text.strip()
            else [
                s.get("text", "") or s.get("content_text", "")
                for s in lec.get("spans", [])
                if isinstance(s, dict)
            ]
        )
        lang_code = _detect_text_language(source_texts)
        question = (
            "قدم ملخصاً شاملاً ومنظماً لأفكار ومفاهيم المحاضرة باللغة العربية."
            if lang_code == "ar"
            else "Provide a comprehensive structured summary of the entire lecture."
        )

        if hasattr(rag_engine, "summarize_lecture"):
            result = rag_engine.summarize_lecture(lecture_id=lecture_id, text=full_text)
            ans_txt = str((result or {}).get("answer") or "")
            ans_lang = _detect_text_language([ans_txt]) if ans_txt.strip() else lang_code
            if ans_lang != lang_code and source_texts:
                rebuilt = _build_strict_language_summary(source_texts, lang_code=lang_code, question=question)
                if rebuilt:
                    result = {**result, "answer": rebuilt}
            elif ans_txt:
                cleaned = _clean_summary_text(ans_txt, lang_code=lang_code, max_lines=55)
                if cleaned:
                    result = {**result, "answer": cleaned}
        else:
            all_points = rag_engine.get_all_chunks()
            lecture_points = (
                [p for p in all_points if p.payload.get("lecture_id") == lecture_id]
                if lecture_id != "default"
                else all_points
            )

            if full_text.strip():
                summary_text = _build_strict_language_summary(full_text.splitlines(), lang_code=lang_code, question=question)
            elif lecture_points:
                if len(lecture_points) == len(all_points):
                    raw_all = rag_engine.summarize_all_lecture(question=question)
                    summary_text = (
                        _clean_summary_text(raw_all, lang_code=lang_code, max_lines=55)
                        if _detect_text_language([str(raw_all or "")]) == lang_code
                        else _build_strict_language_summary(
                            [p.payload.get("text", "") for p in lecture_points],
                            lang_code=lang_code,
                            question=question,
                        )
                    )
                else:
                    texts = []
                    for idx, point in enumerate(lecture_points):
                        words = point.payload.get("text", "").split()
                        texts.append(" ".join(words if idx == 0 else words[20:]))
                    summary_text = _build_strict_language_summary(texts, lang_code=lang_code, question=question)
            else:
                raise HTTPException(
                    status_code=400,
                    detail="No lecture content found to summarize. Upload and process a lecture first.",
                )

            result = {
                "route": "summarize_all",
                "answer": summary_text,
                "verified": "skipped (full lecture)",
                "sources": ["all"],
            }

        response_cache[cache_key] = result
        return {**result, "cached": False}
    except HTTPException:
        raise
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))