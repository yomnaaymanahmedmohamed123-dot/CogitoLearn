"""add07 — Misconception clustering (pure-Python cosine similarity)."""

from .misconception_clustering import (
    AnswerCluster,
    ClusteringResult,
    PatternSuggestion,
    WrongAnswer,
    cluster_wrong_answers,
    cosine_similarity,
    evaluate_clustering,
    normalize_text,
    pattern_prototypes_from_library,
    similarity_matrix,
    suggest_patterns,
    tfidf_vectors,
    tokenize,
)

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
