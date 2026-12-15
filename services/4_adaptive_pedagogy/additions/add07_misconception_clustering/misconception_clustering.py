"""
Misconception clustering for CogitoLearn (addition add07).
===========================================================

Clusters students' *wrong* answers so that answers expressing the same
underlying misconception land in one group, even when worded differently.
Pure standard-library Python: no numpy, no scikit-learn, no network.

Pipeline
--------
1. Normalise + tokenise each answer (Arabic-aware: diacritics, alef/yeh/
   teh-marbuta variants, tatweel; English lower-casing).
2. Build TF-IDF sparse vectors (dict term -> weight), L2-normalised.
   Alternatively, callers may supply precomputed embedding vectors
   (e.g. from Service 2's BGE-M3 embedder) — cosine works the same.
3. Pairwise cosine similarity.
4. Average-linkage agglomerative clustering: repeatedly merge the two
   clusters with the highest mean pairwise similarity while that mean is
   >= ``threshold``.  Deterministic: ties break on member ids.
5. Each cluster reports a medoid (most central member, the best
   "representative wrong answer" to show a teacher), its cohesion
   (mean intra-cluster similarity), and its top TF-IDF terms as a label.

Optionally, clusters can be matched against named misconception patterns
(see ``suggest_patterns``) — designed to join with Service 4's
``misconception_analyzer.pattern_library.PATTERN_LIBRARY`` without
importing it, so this module stays standalone and testable.

Typical use
-----------
>>> answers = [
...     WrongAnswer("a1", "النموذج يتعلم من البيانات التدريبية فقط ولا يعمم"),
...     WrongAnswer("a2", "النموذج يحفظ البيانات التدريبية ولا يعمم على بيانات جديدة"),
...     WrongAnswer("a3", "زيادة عدد الطبقات تجعل النموذج أسرع دائما"),
... ]
>>> result = cluster_wrong_answers(answers, threshold=0.25)
>>> [c.member_ids for c in result.clusters]  # doctest: +SKIP
[['a1', 'a2'], ['a3']]
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "AnswerCluster",
    "ClusteringResult",
    "PatternSuggestion",
    "WrongAnswer",
    "cluster_wrong_answers",
    "cosine_similarity",
    "evaluate_clustering",
    "normalize_text",
    "pattern_prototypes_from_library",
    "similarity_matrix",
    "suggest_patterns",
    "tfidf_vectors",
    "tokenize",
]

# ---------------------------------------------------------------------------
# Text normalisation / tokenisation
# ---------------------------------------------------------------------------

# Arabic diacritics (tashkeel), superscript alef, tatweel.
_DIACRITICS = re.compile(r"[ً-ٰٟـ]")
_ALEF_VARIANTS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا"})
_YEH_VARIANTS = str.maketrans({"ى": "ي", "ئ": "ي"})
_TEH_MARBUTA = str.maketrans({"ة": "ه"})
# Keep letters/digits (any script); everything else is a separator.
_NON_WORD = re.compile(r"[^\w]+", re.UNICODE)

# Small closed-class stopword lists.  Content words are never removed;
# negation words (لا، ليس، not, no) are deliberately KEPT because in wrong
# answers negation often *is* the misconception.
# Stored in *normalised* form (إلى -> الي, على -> علي, أن/إن -> ان, أو -> او)
# because tokenize() compares after normalize_text().
STOPWORDS = frozenset(
    [
        "في",
        "من",
        "الي",
        "علي",
        "عن",
        "ان",
        "ما",
        "هو",
        "هي",
        "كان",
        "كانت",
        "يكون",
        "تكون",
        "هذا",
        "هذه",
        "ذلك",
        "تلك",
        "الذي",
        "التي",
        "مع",
        "عند",
        "لدي",
        "بين",
        "بعد",
        "قبل",
        "ثم",
        "او",
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "of",
        "to",
        "in",
        "on",
        "for",
        "and",
        "or",
        "with",
        "as",
        "by",
        "at",
        "from",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "i",
        "you",
        "he",
        "she",
        "we",
        "they",
    ]
)


def normalize_text(text: str) -> str:
    """Normalise Arabic/English text for comparison.

    Strips diacritics and tatweel, folds alef/yeh/teh-marbuta variants,
    lower-cases Latin, and replaces punctuation with spaces.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    text = unicodedata.normalize("NFKC", text)
    text = _DIACRITICS.sub("", text)
    text = text.translate(_ALEF_VARIANTS).translate(_YEH_VARIANTS)
    text = text.translate(_TEH_MARBUTA)
    text = _NON_WORD.sub(" ", text.lower())
    return " ".join(text.split())


def tokenize(
    text: str, *, remove_stopwords: bool = True, min_length: int = 2
) -> list[str]:
    """Normalise then split into tokens (order preserved)."""
    tokens = normalize_text(text).split()
    out = []
    for tok in tokens:
        if len(tok) < min_length and not tok.isdigit():
            continue
        if remove_stopwords and tok in STOPWORDS:
            continue
        out.append(tok)
    return out


# ---------------------------------------------------------------------------
# Vectors + cosine
# ---------------------------------------------------------------------------

SparseVector = dict[str, float]


def tfidf_vectors(
    texts: Sequence[str], *, remove_stopwords: bool = True, sublinear_tf: bool = True
) -> list[SparseVector]:
    """TF-IDF sparse vectors for ``texts``, each L2-normalised.

    idf uses the smoothed form ``ln((1 + N) / (1 + df)) + 1`` so terms
    present in every document still get a small positive weight instead
    of vanishing (important when a whole class shares vocabulary).
    Empty / stopword-only texts yield ``{}`` (the zero vector).
    """
    docs = [tokenize(t, remove_stopwords=remove_stopwords) for t in texts]
    n = len(docs)
    if n == 0:
        return []
    df: Counter = Counter()
    for doc in docs:
        df.update(set(doc))
    idf = {term: math.log((1 + n) / (1 + count)) + 1.0 for term, count in df.items()}

    vectors: list[SparseVector] = []
    for doc in docs:
        counts = Counter(doc)
        vec: SparseVector = {}
        for term, count in counts.items():
            tf = 1.0 + math.log(count) if sublinear_tf else float(count)
            vec[term] = tf * idf[term]
        vectors.append(_l2_normalise_sparse(vec))
    return vectors


def _l2_normalise_sparse(vec: SparseVector) -> SparseVector:
    norm = math.sqrt(sum(v * v for v in vec.values()))
    if norm == 0.0:
        return {}
    return {k: v / norm for k, v in vec.items()}


def _l2_normalise_dense(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return [0.0] * len(vec)
    return [v / norm for v in vec]


def cosine_similarity(a, b) -> float:
    """Cosine similarity of two sparse dicts or two dense sequences.

    Returns 0.0 when either vector is the zero vector.  Result is
    clamped to [-1, 1] to absorb floating-point drift.
    """
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if not a or not b:
            return 0.0
        # Iterate over the smaller dict.
        if len(a) > len(b):
            a, b = b, a
        dot = sum(w * b.get(term, 0.0) for term, w in a.items())
        norm_a = math.sqrt(sum(w * w for w in a.values()))
        norm_b = math.sqrt(sum(w * w for w in b.values()))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return max(-1.0, min(1.0, dot / (norm_a * norm_b)))
    if isinstance(a, Mapping) or isinstance(b, Mapping):
        raise TypeError("cannot mix sparse and dense vectors")
    if len(a) != len(b):
        raise ValueError(f"dense vectors must share dimension: {len(a)} != {len(b)}")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def similarity_matrix(vectors: Sequence) -> list[list[float]]:
    """Full pairwise cosine matrix (symmetric, diagonal 1 or 0 if empty)."""
    n = len(vectors)
    matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        matrix[i][i] = 1.0 if _is_nonzero(vectors[i]) else 0.0
        for j in range(i + 1, n):
            sim = cosine_similarity(vectors[i], vectors[j])
            matrix[i][j] = sim
            matrix[j][i] = sim
    return matrix


def _is_nonzero(vec) -> bool:
    if isinstance(vec, Mapping):
        return any(v != 0.0 for v in vec.values())
    return any(v != 0.0 for v in vec)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WrongAnswer:
    """One incorrect student answer to be clustered.

    ``embedding`` is optional: when every answer carries one (same
    dimension), clustering uses embeddings instead of TF-IDF text.
    ``pattern_id`` may carry a pre-existing diagnosis (e.g. from
    ``AdvancedErrorDiagnoser``); it is only used for reporting the
    majority known pattern inside a cluster.
    """

    answer_id: str
    text: str
    student_id: str | None = None
    question_id: str | None = None
    concept_id: str | None = None
    pattern_id: str | None = None
    embedding: tuple[float, ...] | None = None


@dataclass(frozen=True)
class AnswerCluster:
    """A group of wrong answers judged to share one misconception."""

    cluster_id: str  # "C1", "C2", ... largest first
    member_ids: tuple[str, ...]  # sorted answer ids
    representative_id: str  # medoid member
    representative_text: str
    size: int
    cohesion: float  # mean intra-cluster cosine
    top_terms: tuple[str, ...] = ()  # TF-IDF label terms
    majority_pattern_id: str | None = None
    student_ids: tuple[str, ...] = ()  # distinct, sorted

    @property
    def is_singleton(self) -> bool:
        """True when this cluster holds exactly one answer."""
        return self.size == 1


@dataclass(frozen=True)
class ClusteringResult:
    """All clusters plus the threshold and vector source that made them."""

    clusters: tuple[AnswerCluster, ...]
    threshold: float
    vector_source: str  # "tfidf" | "embedding"
    n_answers: int

    @property
    def singletons(self) -> tuple[AnswerCluster, ...]:
        """Clusters holding exactly one answer."""
        return tuple(c for c in self.clusters if c.is_singleton)

    @property
    def multi_member_clusters(self) -> tuple[AnswerCluster, ...]:
        """Clusters holding two or more answers."""
        return tuple(c for c in self.clusters if not c.is_singleton)

    def cluster_of(self, answer_id: str) -> AnswerCluster | None:
        """The cluster containing answer_id, or None if unknown."""
        for cluster in self.clusters:
            if answer_id in cluster.member_ids:
                return cluster
        return None

    def to_dict(self) -> dict:
        """JSON-serialisable summary (for APIs / paper tables)."""
        return {
            "threshold": self.threshold,
            "vector_source": self.vector_source,
            "n_answers": self.n_answers,
            "n_clusters": len(self.clusters),
            "clusters": [
                {
                    "cluster_id": c.cluster_id,
                    "member_ids": list(c.member_ids),
                    "representative_id": c.representative_id,
                    "representative_text": c.representative_text,
                    "size": c.size,
                    "cohesion": round(c.cohesion, 4),
                    "top_terms": list(c.top_terms),
                    "majority_pattern_id": c.majority_pattern_id,
                    "student_ids": list(c.student_ids),
                }
                for c in self.clusters
            ],
        }


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------


def _validate_answers(answers: Sequence[WrongAnswer]) -> None:
    ids = [a.answer_id for a in answers]
    if len(set(ids)) != len(ids):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"duplicate answer_id(s): {dupes}")
    for a in answers:
        if not a.answer_id:
            raise ValueError("answer_id must be non-empty")
        if a.embedding is None and not (a.text and a.text.strip()):
            raise ValueError(f"answer {a.answer_id!r} has empty text")


def _answer_vectors(
    answers: Sequence[WrongAnswer],
) -> tuple[list, str, list[SparseVector]]:
    """Return (vectors for clustering, source, tfidf vectors for labels)."""
    tfidf = tfidf_vectors([a.text for a in answers])
    if answers and all(a.embedding is not None for a in answers):
        dims = {len(a.embedding) for a in answers}
        if len(dims) != 1:
            raise ValueError(f"embedding dimensions differ: {sorted(dims)}")
        dense = [_l2_normalise_dense(list(a.embedding)) for a in answers]
        return dense, "embedding", tfidf
    if any(a.embedding is not None for a in answers):
        raise ValueError("either every answer carries an embedding or none may")
    return tfidf, "tfidf", tfidf


def _average_linkage(sim: list[list[float]], threshold: float) -> list[list[int]]:
    """Agglomerative clustering, average linkage, similarity threshold.

    Deterministic: among equally similar merge candidates the pair whose
    sorted member-index tuples are lexicographically smallest wins.
    Complexity O(n^3) worst case — fine for a class/cohort of wrong
    answers (hundreds); see README for the scaling note.
    """
    clusters: list[list[int]] = [[i] for i in range(len(sim))]

    def linkage(c1: list[int], c2: list[int]) -> float:
        """Average-linkage similarity between two clusters."""
        total = sum(sim[i][j] for i in c1 for j in c2)
        return total / (len(c1) * len(c2))

    while len(clusters) > 1:
        best: tuple[float, tuple[int, ...], tuple[int, ...], int, int] | None = None
        for x in range(len(clusters)):
            for y in range(x + 1, len(clusters)):
                score = linkage(clusters[x], clusters[y])
                key = (score, tuple(sorted(clusters[x])), tuple(sorted(clusters[y])))
                if (
                    best is None
                    or score > best[0]
                    or (score == best[0] and key[1:] < best[1:3])
                ):
                    best = (score, key[1], key[2], x, y)
        if best is None or best[0] < threshold:
            break
        _, _, _, x, y = best
        clusters[x] = sorted(clusters[x] + clusters[y])
        del clusters[y]
    return clusters


def _medoid(members: list[int], sim: list[list[float]]) -> int:
    """Member with the highest mean similarity to the other members."""
    if len(members) == 1:
        return members[0]
    return max(
        members,
        key=lambda i: (
            sum(sim[i][j] for j in members if j != i) / (len(members) - 1),
            -i,  # deterministic tie-break: lowest index
        ),
    )


def _cohesion(members: list[int], sim: list[list[float]]) -> float:
    if len(members) < 2:
        return 1.0
    pairs = [sim[i][j] for pos, i in enumerate(members) for j in members[pos + 1 :]]
    return sum(pairs) / len(pairs)


def _top_terms(
    members: list[int], tfidf: list[SparseVector], limit: int = 5
) -> tuple[str, ...]:
    totals: Counter = Counter()
    for i in members:
        for term, weight in tfidf[i].items():
            totals[term] += weight
    ranked = sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))
    return tuple(term for term, _ in ranked[:limit])


def cluster_wrong_answers(
    answers: Sequence[WrongAnswer],
    *,
    threshold: float = 0.35,
    top_terms_limit: int = 5,
) -> ClusteringResult:
    """Cluster wrong answers by cosine similarity.

    ``threshold`` is the minimum *average* pairwise cosine for two
    clusters to merge.  With TF-IDF over short Arabic answers,
    0.25–0.45 is a sane starting band (lower = fewer, broader clusters;
    higher = more, tighter clusters).  With dense embeddings, calibrate
    on labelled data — embedding cosines live on a different scale.

    Clusters are returned largest first (ties: smallest member id), ids
    ``C1..Cn``.  Singleton clusters are kept, not discarded: a lone
    wrong answer is still diagnostic information.
    """
    if not -1.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [-1, 1], got {threshold}")
    answers = list(answers)
    _validate_answers(answers)
    if not answers:
        return ClusteringResult((), threshold, "tfidf", 0)

    vectors, source, tfidf = _answer_vectors(answers)
    sim = similarity_matrix(vectors)
    groups = _average_linkage(sim, threshold)

    built = []
    for members in groups:
        member_ids = tuple(sorted(answers[i].answer_id for i in members))
        rep = _medoid(members, sim)
        known = [answers[i].pattern_id for i in members if answers[i].pattern_id]
        majority = None
        if known:
            counts = Counter(known)
            majority = min(
                counts, key=lambda k: (-counts[k], k)
            )  # most frequent, ties: lowest id
        built.append(
            {
                "member_ids": member_ids,
                "representative_id": answers[rep].answer_id,
                "representative_text": answers[rep].text,
                "size": len(members),
                "cohesion": _cohesion(members, sim),
                "top_terms": _top_terms(members, tfidf, top_terms_limit),
                "majority_pattern_id": majority,
                "student_ids": tuple(
                    sorted(
                        {
                            answers[i].student_id
                            for i in members
                            if answers[i].student_id
                        }
                    )
                ),
            }
        )

    built.sort(key=lambda c: (-c["size"], c["member_ids"][0]))
    clusters = tuple(
        AnswerCluster(cluster_id=f"C{pos}", **data)
        for pos, data in enumerate(built, start=1)
    )
    return ClusteringResult(clusters, threshold, source, len(answers))


# ---------------------------------------------------------------------------
# Matching clusters to named misconception patterns (pattern_library join)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PatternSuggestion:
    """Best-matching misconception pattern for one cluster, with runner-up."""

    cluster_id: str
    pattern_id: str | None  # None when nothing clears min_score
    score: float  # cosine to the best pattern prototype
    runner_up_id: str | None = None
    runner_up_score: float = 0.0


def pattern_prototypes_from_library(library: Mapping[str, object]) -> dict[str, str]:
    """Build ``{pattern_id: prototype_text}`` from a pattern library.

    Duck-typed for Service 4's ``PATTERN_LIBRARY``: each value may be a
    ``MisconceptionPattern`` (uses ``name_ar`` + ``description_ar``) or a
    plain string.  This module never imports the original package.
    """
    prototypes: dict[str, str] = {}
    for pattern_id, pattern in library.items():
        if isinstance(pattern, str):
            prototypes[pattern_id] = pattern
        else:
            name = getattr(pattern, "name_ar", "") or ""
            desc = getattr(pattern, "description_ar", "") or ""
            prototypes[pattern_id] = f"{name} {desc}".strip()
    return prototypes


def suggest_patterns(
    result: ClusteringResult,
    answers: Sequence[WrongAnswer],
    prototypes: Mapping[str, str],
    *,
    min_score: float = 0.10,
) -> tuple[PatternSuggestion, ...]:
    """Suggest a named pattern per cluster by prototype cosine.

    The cluster centroid (mean TF-IDF vector of members, re-normalised)
    is compared with each pattern prototype vector.  TF-IDF is fitted
    jointly over answers + prototypes so both live in the same space.
    A suggestion is only emitted when the best score >= ``min_score``;
    otherwise ``pattern_id`` is ``None`` (a candidate *new* pattern —
    exactly the signal a teacher/researcher wants to inspect).
    """
    if not prototypes:
        raise ValueError("prototypes must be non-empty")
    answers = list(answers)
    _validate_answers(answers)
    by_id = {a.answer_id: a for a in answers}

    pattern_ids = sorted(prototypes)
    corpus = [a.text for a in answers] + [prototypes[p] for p in pattern_ids]
    vectors = tfidf_vectors(corpus)
    answer_vec = {a.answer_id: vectors[i] for i, a in enumerate(answers)}
    pattern_vec = {p: vectors[len(answers) + i] for i, p in enumerate(pattern_ids)}

    suggestions: list[PatternSuggestion] = []
    for cluster in result.clusters:
        centroid: Counter = Counter()
        for member_id in cluster.member_ids:
            if member_id not in by_id:
                raise ValueError(f"cluster member {member_id!r} not in answers")
            for term, weight in answer_vec[member_id].items():
                centroid[term] += weight / cluster.size
        centroid_vec = _l2_normalise_sparse(dict(centroid))

        scored = sorted(
            ((cosine_similarity(centroid_vec, pattern_vec[p]), p) for p in pattern_ids),
            key=lambda sp: (-sp[0], sp[1]),
        )
        best_score, best_id = scored[0]
        runner_score, runner_id = scored[1] if len(scored) > 1 else (0.0, None)
        suggestions.append(
            PatternSuggestion(
                cluster_id=cluster.cluster_id,
                pattern_id=best_id if best_score >= min_score else None,
                score=best_score,
                runner_up_id=runner_id,
                runner_up_score=runner_score,
            )
        )
    return tuple(suggestions)


# ---------------------------------------------------------------------------
# Evaluation helpers (for threshold calibration on labelled data)
# ---------------------------------------------------------------------------


def evaluate_clustering(result: ClusteringResult, gold: Mapping[str, str]) -> dict:
    """Pairwise precision/recall/F1 against gold labels ``answer_id -> label``.

    Only answers present in both the result and ``gold`` are scored.
    Use this to calibrate ``threshold`` on a hand-labelled sample before
    trusting clusters in the paper / in production.
    """
    predicted: dict[str, str] = {}
    for cluster in result.clusters:
        for member_id in cluster.member_ids:
            predicted[member_id] = cluster.cluster_id
    ids = sorted(set(predicted) & set(gold))
    tp = fp = fn = 0
    for pos, a in enumerate(ids):
        for b in ids[pos + 1 :]:
            same_pred = predicted[a] == predicted[b]
            same_gold = gold[a] == gold[b]
            if same_pred and same_gold:
                tp += 1
            elif same_pred:
                fp += 1
            elif same_gold:
                fn += 1
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n_scored": len(ids),
        "pairwise_precision": precision,
        "pairwise_recall": recall,
        "pairwise_f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }
