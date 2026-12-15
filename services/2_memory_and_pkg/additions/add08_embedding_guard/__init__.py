"""Embedding Dimension Guard — CogitoLearn addition 08 (Service 2)."""

from .embedding_guard import (
    EXPECTED_EMBEDDING_DIM,
    EmbeddingDimensionError,
    EmbeddingDimensionGuard,
    validate_collection_vector_size,
    validate_embedding,
    validate_embeddings,
    validate_points,
    validate_query_vector,
)

__all__ = [
    "EXPECTED_EMBEDDING_DIM",
    "EmbeddingDimensionError",
    "EmbeddingDimensionGuard",
    "validate_collection_vector_size",
    "validate_embedding",
    "validate_embeddings",
    "validate_points",
    "validate_query_vector",
]
