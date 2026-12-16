import traceback
from typing import Any, Dict, List
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from api_routes.services_registry import lecture_store, rag_engine, MissingAPIKeyError

router = APIRouter(prefix="/rag", tags=["RAG & Verification"])
response_cache: Dict[str, Dict[str, Any]] = {}

PART_PROMPT = """Summarize the following lecture excerpt into concise bullet points.
Use ONLY the excerpt. Keep key definitions, advantages and disadvantages.

Excerpt:
{content}

Bullet points:"""

FINAL_PROMPT = """You are an AI Academic Tutor.
Combine the partial summaries below into ONE clear, well-organized summary of the lecture.
Use ONLY the partial summaries. Reply in the same language as the student's request.

Student request: {question}

Partial summaries:
{partials}

Final summary:"""


class ChatRequest(BaseModel):
    question: str
    lecture_id: str = "default"


def _summarize_texts_map_reduce(texts: List[str], question: str, batch_chars: int = 4500) -> str:
    batches: List[str] = []
    cur = ""
    for text in texts:
        if cur and len(cur) + len(text) > batch_chars:
            batches.append(cur)
            cur = ""
        cur = f"{cur} {text}".strip() if cur else text
    if cur:
        batches.append(cur)

    partials = [
        rag_engine.llm.call_llm(PART_PROMPT.format(content=batch), max_tokens=350)
        for batch in batches
    ]
    return rag_engine.llm.call_llm(
        FINAL_PROMPT.format(question=question, partials="\n\n".join(partials)),
        max_tokens=900,
    )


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
        question = "Provide a comprehensive structured summary of the entire lecture."

        if hasattr(rag_engine, "summarize_lecture"):
            result = rag_engine.summarize_lecture(lecture_id=lecture_id, text=full_text)
        else:
            all_points = rag_engine.get_all_chunks()
            lecture_points = (
                [p for p in all_points if p.payload.get("lecture_id") == lecture_id]
                if lecture_id != "default"
                else all_points
            )

            if full_text.strip():
                summary_text = _summarize_texts_map_reduce(full_text.splitlines(), question=question)
            elif lecture_points:    
                if len(lecture_points) == len(all_points):
                    summary_text = rag_engine.summarize_all_lecture(question=question)
                else:
                    texts = []
                    for idx, point in enumerate(lecture_points):
                        words = point.payload.get("text", "").split()
                        texts.append(" ".join(words if idx == 0 else words[20:]))
                    summary_text = _summarize_texts_map_reduce(texts, question=question)
            elif full_text.strip():
                summary_text = _summarize_texts_map_reduce([full_text], question=question)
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
