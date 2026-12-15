"""Settled embedding-dimension contract (add08, Mohamed Alaa — vectors/PKG).

BGE-M3 dense vectors are 1024-dimensional. That is now the single
contract (``common.contracts.EMBEDDING_DIMENSION``): the embedder, the
Qdrant collection size, and every upsert/query vector are validated
against it by the add08 guard before reaching Qdrant. A 768-vector
means the wrong model produced it — fix the model, never pad/truncate.
"""

from __future__ import annotations

from common.additions_loader import load_addition
from common.contracts import EMBEDDING_DIMENSION

_guard = load_addition(
    "2_memory_and_pkg", "add08_embedding_guard", "embedding_guard.py"
)

assert _guard.EXPECTED_EMBEDDING_DIM == EMBEDDING_DIMENSION == 1024

EmbeddingDimensionError = _guard.EmbeddingDimensionError
validate_embedding = _guard.validate_embedding
validate_embeddings = _guard.validate_embeddings
validate_query_vector = _guard.validate_query_vector
validate_points = _guard.validate_points
validate_collection_vector_size = _guard.validate_collection_vector_size

__all__ = [
    "EMBEDDING_DIMENSION",
    "EmbeddingDimensionError",
    "validate_embedding",
    "validate_embeddings",
    "validate_query_vector",
    "validate_points",
    "validate_collection_vector_size",
]
