import logging
import re
import time
from typing import Dict, Any, List, Optional, Tuple

from common.contracts import VerifiedResponse, AtomicClaim
from .llm_adapters.gemini_orchestrator import GeminiOrchestrator
from .routers.adaptive_router import AdaptiveRouter
from .routers.query_decomposer import QueryDecomposer
from .verifiers.nli_verifier import NLIVerifier

logger = logging.getLogger(__name__)

QA_PROMPT = """You are an AI Academic Tutor.
Answer the student's question using ONLY the provided context.
If the answer is not in the context, reply exactly: "The information is not available in the lecture."
Reply in the same language as the question. Be accurate and concise.
{extra}
Context:
{context}

Student Question:
{question}

Answer:"""

SUMMARY_PROMPT = """You are an AI Academic Tutor.
Summarize the following lecture content into clear, well-organized key points.
Use ONLY the provided content. Do not add outside information.
Reply in the same language as the student's request.

Student request: {question}

Content:
{context}

Summary:"""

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

NOT_AVAILABLE = "المعلومة دي مش موجودة في المحاضرة. / The information is not available in the lecture."
OUT_OF_SCOPE = "أنا مساعد أكاديمي، اسألني عن محتوى المحاضرة أو اطلب تلخيص. / I can only help with lecture content."


class RAGEngine:
    """
    Main Service 3 Engine coordinating:
- Adaptive Routing
- Qdrant Vector Retrieval (Dense BGE-M3)
- Response Generation (Groq/Gemini LLM)
- Fact-checking Verification
- Map-Reduce Full Lecture Summarization
    """

    def __init__(
        self,
        memory_service=None,
        llm: Optional[GeminiOrchestrator] = None,
        min_score: float = 0.40,
        lexical_min_score: float = 0.05,
    ):
        self.memory_service = memory_service
        # 0.40 is calibrated for BGE-M3/Gemini vectors. The offline lexical
        # embedder scores by shared tokens, which is far lower for a short query
        # against a 100-word chunk, so it needs its own threshold.
        self.lexical_min_score = lexical_min_score
        self.llm = llm or GeminiOrchestrator()
        self.router = AdaptiveRouter(self.llm)
        self.decomposer = QueryDecomposer()
        self.verifier = NLIVerifier(self.llm)
        self.min_score = min_score

    def score_threshold(self) -> float:
        embedder = getattr(self.memory_service, "embedder", None)
        backend = getattr(embedder, "backend", "semantic") if embedder is not None else "semantic"
        return self.min_score if backend in ("gemini", "semantic") else self.lexical_min_score

    @staticmethod
    def _scope(lecture_id: Optional[str]) -> Optional[str]:
        """Resolve the lecture a question is scoped to.

        "default" (and an empty value) means the caller did not pick a lecture,
        so the search runs over the whole index exactly as before.
        """
        if not lecture_id or lecture_id == "default":
            return None
        return lecture_id

    def _lecture_filter(self, lecture_id: Optional[str]) -> Any:
        scope = self._scope(lecture_id)
        if scope is None or not self.memory_service:
            return None
        builder = getattr(self.memory_service.qdrant, "lecture_filter", None)
        if callable(builder):
            return builder(scope)
        try:
            from qdrant_client.http import models as qdrant_models
        except ImportError:
            qdrant_models = None

        if qdrant_models is None:
            return {"lecture_id": scope}

        return qdrant_models.Filter(
            must=[
                qdrant_models.FieldCondition(
                    key="lecture_id", match=qdrant_models.MatchValue(value=scope)
                )
            ]
        )

    def _in_scope(self, points: List[Any], lecture_id: Optional[str]) -> List[Any]:
        """Keep only points that belong to the requested lecture.

        The store filter already does this; the check here keeps a store that
        ignores the filter from mixing another lecture's evidence into an answer.
        """
        scope = self._scope(lecture_id)
        if scope is None:
            return points
        return [
            p for p in points
            if (getattr(p, "payload", {}) or {}).get("lecture_id") in (scope, None)
        ]

    def retrieve(self, query: str, top_k: int = 3, lecture_id: Optional[str] = None) -> List[Any]:
        if not self.memory_service:
            return []
        embedder = getattr(self.memory_service, "embedder", None)
        q_emb = embedder.encode_query(query) if callable(getattr(embedder, "encode_query", None)) else []
        query_filter = self._lecture_filter(lecture_id)
        search_kwargs: Dict[str, Any] = {}
        if query_filter is not None:
            search_kwargs["query_filter"] = query_filter

        hits: List[Any] = []
        qdrant = getattr(self.memory_service, "qdrant", None)
        if qdrant is not None and hasattr(qdrant, "search"):
            try:
                hits = list(
                    qdrant.search(
                        collection_name=self.memory_service.collection_name,
                        query_vector=q_emb,
                        limit=top_k,
                        score_threshold=self.score_threshold(),
                        **search_kwargs,
                    )
                    or []
                )
            except Exception as exc:
                logger.warning("Qdrant search failed in fallback mode (%s); using lexical scan.", exc)
                hits = []

        if hits:
            return self._in_scope(hits, lecture_id)

        stop = {
            "ما", "ماذا", "لماذا", "كيف", "متى", "أين", "هل", "من", "في", "على", "عن", "إلى",
            "the", "is", "of", "and", "to", "a", "an",
        }
        tokens = [
            w.lower()
            for w in re.findall(r"[\w\u0600-\u06FF]+", query or "")
            if len(w) > 1 and w.lower() not in stop
        ]
        if not tokens:
            return self._in_scope(self.get_all_chunks(), lecture_id)[:top_k]

        scored = []
        for pt in self._in_scope(self.get_all_chunks(), lecture_id):
            text = ((getattr(pt, "payload", None) or {}).get("text") or "").lower()
            if not text:
                continue
            overlap = sum(1 for tok in tokens if tok in text)
            if overlap > 0:
                scored.append((overlap, pt))

        scored.sort(key=lambda item: item[0], reverse=True)
        if scored:
            return [pt for _, pt in scored[:top_k]]
        return self._in_scope(self.get_all_chunks(), lecture_id)[:top_k]

    def get_all_chunks(self) -> List[Any]:
        if not self.memory_service:
            return []
        return self.memory_service.qdrant.scroll_all(self.memory_service.collection_name)

    def build_context(self, points: List[Any]) -> str:
        return "\n\n".join(
            f"[Chunk {p.payload.get('chunk_id')}]\n{p.payload.get('text')}" for p in points
        )

    def summarize_all_lecture(
        self, question: str, batch_chars: int = 4500, lecture_id: Optional[str] = None
    ) -> str:
        points = self._in_scope(self.get_all_chunks(), lecture_id)
        texts = []
        for i, p in enumerate(points):
            words = (p.payload.get("text") or "").split()
            texts.append(" ".join(words if i == 0 else words[20:]))

        batches, cur = [], ""
        for t in texts:
            if cur and len(cur) + len(t) > batch_chars:
                batches.append(cur)
                cur = ""
            cur += " " + t
        if cur:
            batches.append(cur)

        partials = [
            self.llm.call_llm(PART_PROMPT.format(content=b), max_tokens=350) for b in batches
        ]
        return self.llm.call_llm(
            FINAL_PROMPT.format(question=question, partials="\n\n".join(partials)),
            max_tokens=900,
        )

    def answer_question(
        self, question: str, strict: bool = False, lecture_id: Optional[str] = None
    ) -> Tuple[Optional[str], List[Any]]:
        points = self.retrieve(question, top_k=3, lecture_id=lecture_id)
        if not points:
            return None, []
        context = self.build_context(points)
        extra = (
            "IMPORTANT: Every claim must be directly supported by the context. Do not add anything else."
            if strict
            else ""
        )
        prompt = QA_PROMPT.format(extra=extra, context=context, question=question)
        answer = self.llm.call_llm(prompt)
        return answer, points

    def summarize(
        self, question: str, route: str, topic: str = "", lecture_id: Optional[str] = None
    ) -> Tuple[Optional[str], List[Any]]:
        if route == "summarize_all":
            return self.summarize_all_lecture(question, lecture_id=lecture_id), []
        points = self.retrieve(topic or question, top_k=6, lecture_id=lecture_id)
        if not points:
            return None, []
        context = self.build_context(points)
        answer = self.llm.call_llm(
            SUMMARY_PROMPT.format(question=question, context=context), max_tokens=900
        )
        return answer, points

    @staticmethod
    def _source_details(points: List[Any]) -> List[Dict[str, Any]]:
        """Identify every chunk an answer rests on: which lecture, which chunk,
        how well it scored, and the opening words of its text."""
        details: List[Dict[str, Any]] = []
        for p in points:
            payload = getattr(p, "payload", {}) or {}
            text = payload.get("text", "") or ""
            score = getattr(p, "score", None)
            details.append(
                {
                    "lecture_id": payload.get("lecture_id"),
                    "chunk_id": payload.get("chunk_id"),
                    "score": round(float(score), 4) if score is not None else None,
                    "snippet": text[:180] + ("..." if len(text) > 180 else ""),
                }
            )
        return details

    def ask(
        self, question: str, verbose: bool = True, lecture_id: Optional[str] = None
    ) -> Dict[str, Any]:
        route_info = self.router.route_query(question)
        route = route_info["route"]

        if route == "out_of_scope":
            return {
                "route": route,
                "answer": OUT_OF_SCOPE,
                "verified": None,
                "sources": [],
                "source_details": [],
                "abstained": True,
                "abstain_reason": "out_of_scope",
            }

        if route == "summarize_all":
            answer, points = self.summarize(question, route, lecture_id=lecture_id)
            return {
                "route": route,
                "answer": answer,
                "verified": "skipped (full lecture)",
                "sources": ["all"],
                "source_details": self._source_details(points),
                "abstained": False,
                "abstain_reason": None,
            }

        for attempt in range(2):
            if route == "qa":
                answer, points = self.answer_question(
                    question, strict=(attempt == 1), lecture_id=lecture_id
                )
            else:
                answer, points = self.summarize(
                    question, route, route_info.get("topic", ""), lecture_id=lecture_id
                )

            if answer is None or "not available in the lecture" in answer.lower():
                return {
                    "route": route,
                    "answer": NOT_AVAILABLE,
                    "verified": None,
                    "sources": [],
                    "source_details": [],
                    "abstained": True,
                    "abstain_reason": "no_evidence",
                }

            context = self.build_context(points)
            check = self.verifier.verify(question, answer, context)
            if check["grounded"]:
                sources = [p.payload.get("chunk_id") for p in points]
                return {
                    "route": route,
                    "answer": answer,
                    "verified": True,
                    "score": check.get("score"),
                    "sources": sources,
                    "source_details": self._source_details(points),
                    "abstained": False,
                    "abstain_reason": None,
                }

        return {
            "route": route,
            "answer": NOT_AVAILABLE,
            "verified": False,
            "sources": [],
            "source_details": [],
            "abstained": True,
            "abstain_reason": "not_grounded",
        }

    def answer_query(self, question: str, lecture_id: str = "default") -> Dict[str, Any]:
        """Answer a student question, optionally scoped to one lecture.

        This is the entry point the API gateway calls; it keeps the lecture the
        question is about all the way down to retrieval.
        """
        return self.ask(question, lecture_id=lecture_id)