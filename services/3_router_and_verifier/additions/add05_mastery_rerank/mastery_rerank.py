"""
Mastery-Aware RAG Reranking (CogitoLearn addition add05)
=========================================================
إعادة ترتيب نتائج الاسترجاع (RAG) بحسب ضعف مفاهيم الطالب.

الفكرة
------
الاسترجاع العادي في Service 3 يرتّب المقاطع (chunks) بتشابهها مع السؤال فقط.
هذا الموديول يضيف طبقة إعادة ترتيب (reranking) بعد الاسترجاع وقبل بناء
السياق (context): المقطع الذي يشرح مفهومًا الطالب ضعيف فيه (BKT mastery
منخفضة من Service 4) يُرفَع، والمقطع الذي يشرح مفهومًا أتقنه الطالب يُخفَض
نسبيًا — من غير أن يُسمح للضعف أبدًا بأن "ينقذ" مقطعًا غير ذي صلة بالسؤال.

المعادلة
--------
    weakness(c)      = 1 - p_mastery(c)                     (من BKT)
    chunk_weakness   = aggregate(weakness(c) for c in chunk.concept_ids)
                       (+ ضعف المتطلبات السابقة prerequisites بخصم، اختياري)
    base_score       = alpha * relevance_norm + beta * chunk_weakness
    final selection  = MMR(base_score, diversity over concept overlap)

ضمانات (guardrails)
-------------------
1. أرضية الصلة (relevance floor): أي مقطع درجته الأصلية < min_relevance
   يُستبعَد قبل أي رفع — الضعف لا يعوّض عدم الصلة (يحافظ على بوابة
   min_score=0.40 الموجودة أصلًا في RAGEngine.retrieve).
2. لا ملف إتقان (profile فارغ) => الترتيب الأصلي كما هو (identity)،
   فالموديول آمن عند غياب بيانات Service 4.
3. حتمي (deterministic): التعادل يُكسَر بالترتيب الأصلي، لا عشوائية.
4. قابل للتفسير: كل نتيجة تحمل تفكيك درجتها (breakdown) وسببًا نصيًا.
5. بلا تبعيات خارجية (stdlib فقط) ولا يعدّل كائنات النتائج الأصلية.

المدخلات المتوقعة
-----------------
- مرشحات: كائنات Qdrant-like لها ``.score`` و``.payload`` (كما يعيدها
  ``RAGEngine.retrieve``)، أو dicts، أو ``Candidate`` من هذا الموديول.
  معرّفات المفاهيم تُقرأ من ``payload["concept_ids"]`` أو
  ``payload["concept_id"]`` أو ``payload["extra_metadata"]["concept_ids"]``.
- الإتقان: dict {concept_id: p_mastery}، أو قائمة حالات
  ``StudentConceptMastery`` (عقد common/contracts.py) ككائنات أو dicts.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "Candidate",
    "MasteryProfile",
    "MasteryReranker",
    "RerankConfig",
    "RerankedResult",
    "candidate_from_point",
    "rerank_points",
]

# BKT prior used across CogitoLearn (StudentConceptMastery.bkt_p_mastery=0.15)
DEFAULT_UNKNOWN_MASTERY = 0.15


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


# --------------------------------------------------------------------------
# Data types
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Candidate:
    """One retrieved chunk, normalised from any retriever output shape."""

    chunk_id: Any
    relevance: float  # original retriever score
    concept_ids: tuple[str, ...] = ()
    text: str = ""
    source: Any = None  # original object, returned untouched
    original_rank: int = 0


@dataclass
class MasteryProfile:
    """Per-concept BKT mastery for one student: concept_id -> p_mastery."""

    mastery: dict[str, float] = field(default_factory=dict)
    unknown_mastery: float = DEFAULT_UNKNOWN_MASTERY

    def __post_init__(self) -> None:
        self.mastery = {str(k): _clamp01(v) for k, v in dict(self.mastery).items()}
        self.unknown_mastery = _clamp01(self.unknown_mastery)

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, float], **kw: Any) -> MasteryProfile:
        """Build a profile from a plain {concept_id: p_mastery} mapping."""
        return cls(mastery=dict(mapping), **kw)

    @classmethod
    def from_student_states(cls, states: Iterable[Any], **kw: Any) -> MasteryProfile:
        """Accept StudentConceptMastery objects (Service 4 / contracts.py) or dicts."""
        mastery: dict[str, float] = {}
        for s in states or []:
            if isinstance(s, Mapping):
                cid, p = s.get("concept_id"), s.get("bkt_p_mastery", s.get("p_mastery"))
            else:
                cid = getattr(s, "concept_id", None)
                p = getattr(s, "bkt_p_mastery", getattr(s, "p_mastery", None))
            if cid is not None and p is not None:
                mastery[str(cid)] = float(p)
        return cls(mastery=mastery, **kw)

    @property
    def is_empty(self) -> bool:
        """True when no concept mastery is known yet."""
        return not self.mastery

    def p_mastery(self, concept_id: str) -> float:
        """Mastery of a concept, or unknown_mastery when untracked."""
        return self.mastery.get(str(concept_id), self.unknown_mastery)

    def weakness(self, concept_id: str) -> float:
        """1 - p_mastery: how much this concept needs teaching."""
        return 1.0 - self.p_mastery(concept_id)

    def weakest(self, n: int = 5) -> list[tuple[str, float]]:
        """The n weakest tracked concepts, weakest first."""
        return sorted(self.mastery.items(), key=lambda kv: kv[1])[:n]


@dataclass(frozen=True)
class RerankConfig:
    """Weights and guardrails for mastery-aware reranking (see module docstring)."""

    alpha: float = 0.70  # weight: relevance to the question
    beta: float = 0.30  # weight: weakness of taught concepts
    min_relevance: float = 0.40  # floor; mirrors RAGEngine.min_score
    top_k: int | None = None  # None = return all survivors
    aggregation: str = "max"  # "max" | "mean" over a chunk's concepts
    diversity_lambda: float = 0.15  # MMR penalty for concept overlap (0 = off)
    prereq_discount: float = 0.5  # weight of prerequisite weakness vs direct
    # Default False: Qdrant cosine scores are already ~[0,1]; min-max inside a
    # small candidate set would stretch a 0.90-vs-0.85 gap into 1.0-vs-0.0 and
    # drown the weakness signal. Enable only for retrievers with odd scales.
    normalize_relevance: bool = False

    def __post_init__(self) -> None:
        if self.alpha < 0 or self.beta < 0 or (self.alpha + self.beta) <= 0:
            raise ValueError("alpha/beta must be >= 0 and not both zero")
        if self.aggregation not in ("max", "mean"):
            raise ValueError("aggregation must be 'max' or 'mean'")
        if not 0.0 <= self.diversity_lambda <= 1.0:
            raise ValueError("diversity_lambda must be in [0, 1]")
        if not 0.0 <= self.prereq_discount <= 1.0:
            raise ValueError("prereq_discount must be in [0, 1]")
        if self.top_k is not None and self.top_k <= 0:
            raise ValueError("top_k must be positive or None")


@dataclass
class RerankedResult:
    """One reranked chunk with its score decomposition for explainability."""

    candidate: Candidate
    final_score: float
    relevance_norm: float
    chunk_weakness: float
    weakest_concept: str | None
    weakest_concept_mastery: float | None
    promoted_by: int  # original_rank - new_rank (>0 = moved up)
    explanation: str

    @property
    def chunk_id(self) -> Any:
        """Id of the underlying retrieval chunk."""
        return self.candidate.chunk_id

    @property
    def source(self) -> Any:
        """Source document of the underlying chunk."""
        return self.candidate.source

    def breakdown(self) -> dict[str, Any]:
        """Score decomposition as a dict, for logging / debugging."""
        return {
            "chunk_id": self.chunk_id,
            "final_score": round(self.final_score, 6),
            "relevance": self.candidate.relevance,
            "relevance_norm": round(self.relevance_norm, 6),
            "chunk_weakness": round(self.chunk_weakness, 6),
            "weakest_concept": self.weakest_concept,
            "weakest_concept_mastery": self.weakest_concept_mastery,
            "original_rank": self.candidate.original_rank,
            "promoted_by": self.promoted_by,
            "explanation": self.explanation,
        }


# --------------------------------------------------------------------------
# Adapters: retriever output -> Candidate
# --------------------------------------------------------------------------
def _concept_ids_from_payload(payload: Mapping[str, Any]) -> tuple[str, ...]:
    ids: list[str] = []
    raw = payload.get("concept_ids")
    if raw is None and isinstance(payload.get("extra_metadata"), Mapping):
        raw = payload["extra_metadata"].get("concept_ids")
    if isinstance(raw, (list, tuple)):
        ids.extend(str(c) for c in raw if c is not None)
    elif raw is not None:
        ids.append(str(raw))
    single = payload.get("concept_id")
    if single is not None and str(single) not in ids:
        ids.append(str(single))
    return tuple(ids)


def candidate_from_point(point: Any, original_rank: int = 0) -> Candidate:
    """Normalise a Qdrant point / dict / Candidate into a Candidate."""
    if isinstance(point, Candidate):
        return Candidate(
            point.chunk_id,
            point.relevance,
            point.concept_ids,
            point.text,
            point.source if point.source is not None else point,
            original_rank,
        )
    if isinstance(point, Mapping):
        payload = point.get("payload") or point
        score = point.get("score", point.get("relevance", 0.0))
    else:  # Qdrant ScoredPoint-like
        payload = getattr(point, "payload", None) or {}
        score = getattr(point, "score", getattr(point, "relevance", 0.0))
    if not isinstance(payload, Mapping):
        payload = {}
    return Candidate(
        chunk_id=payload.get("chunk_id", getattr(point, "id", original_rank)),
        relevance=float(score or 0.0),
        concept_ids=_concept_ids_from_payload(payload),
        text=str(payload.get("text", "")),
        source=point,
        original_rank=original_rank,
    )


# --------------------------------------------------------------------------
# Reranker
# --------------------------------------------------------------------------
class MasteryReranker:
    """
    Usage:
        reranker = MasteryReranker(RerankConfig(top_k=3))
        results  = reranker.rerank(points, profile)      # detailed results
        points2  = reranker.rerank_points(points, profile)  # original objects
    `prerequisites`: optional {concept_id: [prerequisite_concept_id, ...]}
    from the PKG (Service 2) — a chunk teaching a concept whose prerequisite
    the student is weak in also gets (discounted) credit.
    """

    def __init__(
        self,
        config: RerankConfig | None = None,
        prerequisites: Mapping[str, Sequence[str]] | None = None,
    ):
        self.config = config or RerankConfig()
        self.prerequisites = {
            str(k): [str(p) for p in v] for k, v in (prerequisites or {}).items()
        }

    # -- scoring pieces ----------------------------------------------------
    def _chunk_weakness(
        self, cand: Candidate, profile: MasteryProfile
    ) -> tuple[float, str | None, float | None]:
        if not cand.concept_ids:
            return 0.0, None, None
        per_concept: dict[str, float] = {}
        for cid in cand.concept_ids:
            w = profile.weakness(cid)
            for pre in self.prerequisites.get(cid, []):
                w = max(w, self.config.prereq_discount * profile.weakness(pre))
            per_concept[cid] = w
        weakest = max(per_concept, key=lambda c: per_concept[c])
        if self.config.aggregation == "mean":
            agg = sum(per_concept.values()) / len(per_concept)
        else:
            agg = per_concept[weakest]
        return agg, weakest, profile.p_mastery(weakest)

    @staticmethod
    def _jaccard(a: tuple[str, ...], b: tuple[str, ...]) -> float:
        sa, sb = set(a), set(b)
        if not sa or not sb:
            return 0.0
        return len(sa & sb) / len(sa | sb)

    # -- main entry points -------------------------------------------------
    def rerank(
        self, points: Sequence[Any], profile: MasteryProfile | None
    ) -> list[RerankedResult]:
        """Rerank retrieval points for this student; relevance floor applies first."""
        cfg = self.config
        candidates = [candidate_from_point(p, i) for i, p in enumerate(points or [])]
        # Guardrail 1: relevance floor — weakness never rescues irrelevance.
        survivors = [c for c in candidates if c.relevance >= cfg.min_relevance]
        if not survivors:
            return []

        # Guardrail 2: no mastery data -> original retrieval order, untouched.
        if profile is None or profile.is_empty:
            ordered = survivors[: cfg.top_k] if cfg.top_k else survivors
            return [
                RerankedResult(
                    candidate=c,
                    final_score=c.relevance,
                    relevance_norm=c.relevance,
                    chunk_weakness=0.0,
                    weakest_concept=None,
                    weakest_concept_mastery=None,
                    promoted_by=0,
                    explanation="no mastery profile: original retrieval order kept",
                )
                for c in ordered
            ]

        # Normalise relevance within the set so alpha/beta are comparable
        # even when the retriever's raw score scale differs.
        rels = [c.relevance for c in survivors]
        lo, hi = min(rels), max(rels)
        scored = []
        for c in survivors:
            if cfg.normalize_relevance and hi > lo:
                rel_norm = (c.relevance - lo) / (hi - lo)
            else:
                rel_norm = _clamp01(c.relevance)
            weakness, weakest, weakest_p = self._chunk_weakness(c, profile)
            base = cfg.alpha * rel_norm + cfg.beta * weakness
            scored.append([c, base, rel_norm, weakness, weakest, weakest_p])

        # Greedy MMR selection: base score minus diversity penalty for
        # repeating concepts already selected (avoids 3 chunks all teaching
        # the same weak concept while another weak concept is ignored).
        selected: list[list] = []
        pool = list(scored)
        limit = cfg.top_k or len(pool)
        while pool and len(selected) < limit:

            def mmr_key(item: list) -> tuple[float, int]:
                """MMR selection key: penalised score, then original position."""
                overlap = max(
                    (
                        self._jaccard(item[0].concept_ids, s[0].concept_ids)
                        for s in selected
                    ),
                    default=0.0,
                )
                return (
                    item[1] - cfg.diversity_lambda * overlap,
                    -item[0].original_rank,
                )  # deterministic tie-break

            best = max(pool, key=mmr_key)
            pool.remove(best)
            selected.append(best)

        results: list[RerankedResult] = []
        for new_rank, (c, base, rel_norm, weakness, weakest, weakest_p) in enumerate(
            selected
        ):
            promoted = c.original_rank - new_rank
            if weakest is None:
                why = "no concept tags on chunk: ranked by relevance only"
            elif promoted > 0:
                why = (
                    f"promoted {promoted}: teaches weak concept '{weakest}' "
                    f"(mastery={weakest_p:.2f})"
                )
            elif promoted < 0:
                why = (
                    f"demoted {-promoted}: concepts already mastered "
                    f"(weakest '{weakest}' mastery={weakest_p:.2f})"
                )
            else:
                why = f"kept rank: weakest concept '{weakest}' mastery={weakest_p:.2f}"
            results.append(
                RerankedResult(
                    candidate=c,
                    final_score=base,
                    relevance_norm=rel_norm,
                    chunk_weakness=weakness,
                    weakest_concept=weakest,
                    weakest_concept_mastery=weakest_p,
                    promoted_by=promoted,
                    explanation=why,
                )
            )
        return results

    def rerank_points(
        self, points: Sequence[Any], profile: MasteryProfile | None
    ) -> list[Any]:
        """Drop-in for RAGEngine: same point objects, mastery-aware order."""
        return [r.source for r in self.rerank(points, profile)]


def rerank_points(
    points: Sequence[Any],
    profile: MasteryProfile | None,
    config: RerankConfig | None = None,
    prerequisites: Mapping[str, Sequence[str]] | None = None,
) -> list[Any]:
    """One-call convenience wrapper around MasteryReranker.rerank_points."""
    return MasteryReranker(config, prerequisites).rerank_points(points, profile)
