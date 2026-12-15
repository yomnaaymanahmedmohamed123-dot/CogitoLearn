"""Embedding Dimension Guard for CogitoLearn Service 2 (Memory & PKG).

Regression being prevented
---------------------------
The Qdrant collection was created with ``vector_size=1024`` (the BGE-M3
dense dimension) while the embedder actually produced 768-dimensional
vectors.  Nothing checked the dimension locally, so the mismatch only
surfaced inside Qdrant at upsert time and lecture ingestion failed with
an opaque HTTP 500.

This guard validates every vector *before* it reaches Qdrant and raises
:class:`EmbeddingDimensionError` with the expected/actual dimensions and
the offending position, so the failure is immediate, local and readable.

Design rules
------------
* Stdlib only.  NumPy arrays are accepted by duck-typing (``shape`` /
  ``dtype``) but NumPy is never imported, so the guard adds no dependency.
* Strict by default: exactly ``EXPECTED_EMBEDDING_DIM`` (1024) finite
  numbers in a flat 1-D sequence.
* Never "fixes" a vector.  Padding a 768-vector with zeros or truncating
  a longer one would silently corrupt the embedding space; a mismatch is
  a configuration/model error and must be fixed at the source.
* Batch validation is atomic: all vectors are checked before the caller
  is allowed to upsert any of them, so a bad chunk cannot leave a
  half-indexed lecture behind.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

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

#: BGE-M3 dense embedding dimension; also the Qdrant collection size used
#: by Service 2 (``ensure_collection(..., vector_size=1024)``).
EXPECTED_EMBEDDING_DIM = 1024


class EmbeddingDimensionError(ValueError):
    """A vector does not match the expected embedding dimension.

    Attributes:
        expected: The dimension the Qdrant collection was created with.
        actual:   The dimension that was actually produced (``None`` when
                  the value is not a vector at all).
        context:  Where the bad vector came from, e.g. ``"chunk[3]"``.
    """

    def __init__(
        self,
        expected: int,
        actual: int | None,
        context: str = "embedding",
        detail: str = "",
    ) -> None:
        self.expected = expected
        self.actual = actual
        self.context = context
        actual_text = "not a 1-D numeric vector" if actual is None else str(actual)
        message = (
            f"Embedding dimension mismatch in {context}: "
            f"expected {expected} (BGE-M3 / Qdrant collection size), "
            f"got {actual_text}. Refusing to send this vector to Qdrant. "
            "Check that the embedder model matches the collection "
            "configuration; do not pad or truncate the vector."
        )
        if detail:
            message = f"{message} ({detail})"
        super().__init__(message)


def _check_expected_dim(expected_dim: int) -> int:
    if isinstance(expected_dim, bool) or not isinstance(expected_dim, int):
        raise ValueError(  # noqa: TRY004 -- ValueError is the tested public contract
            f"expected_dim must be a positive int, got {expected_dim!r}"
        )
    if expected_dim <= 0:
        raise ValueError(f"expected_dim must be positive, got {expected_dim}")
    return expected_dim


def _is_number(value: Any) -> bool:
    # bool is a subclass of int but is never a legitimate embedding value.
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_array_like(vector: Any, expected_dim: int, context: str) -> bool:
    """Validate a NumPy-style array by duck-typing. Returns True if handled."""
    shape = getattr(vector, "shape", None)
    dtype = getattr(vector, "dtype", None)
    if shape is None or dtype is None:
        return False
    shape = tuple(shape)
    if len(shape) != 1:
        raise EmbeddingDimensionError(
            expected_dim,
            shape[-1] if shape else None,
            context,
            detail=f"array shape is {shape}, expected a flat ({expected_dim},) vector; "
            "flatten/reshape at the embedder, not here",
        )
    if shape[0] != expected_dim:
        raise EmbeddingDimensionError(expected_dim, int(shape[0]), context)
    kind = getattr(dtype, "kind", "")
    if kind not in ("f", "i", "u"):
        raise EmbeddingDimensionError(
            expected_dim,
            int(shape[0]),
            context,
            detail=f"array dtype {dtype} is not numeric",
        )
    if kind == "f":
        # tolist() keeps this NumPy-free; 1024 floats is trivial to scan.
        for i, value in enumerate(vector.tolist()):
            if not math.isfinite(value):
                raise EmbeddingDimensionError(
                    expected_dim,
                    int(shape[0]),
                    context,
                    detail=f"element [{i}] is not finite ({value!r})",
                )
    return True


def validate_embedding(
    vector: Any,
    *,
    expected_dim: int = EXPECTED_EMBEDDING_DIM,
    context: str = "embedding",
) -> Any:
    """Return ``vector`` unchanged if it is a valid embedding, else raise.

    Accepts a flat list/tuple of finite numbers or a 1-D NumPy array.
    Rejects (among others) the 768-dimensional regression vector, empty
    or nested sequences, strings, scalars, 2-D arrays such as shape
    ``(1, 1024)``, and NaN/inf elements.
    """
    expected_dim = _check_expected_dim(expected_dim)

    if vector is None or isinstance(vector, (str, bytes, bytearray, dict)):
        raise EmbeddingDimensionError(expected_dim, None, context)
    if _validate_array_like(vector, expected_dim, context):
        return vector
    if not isinstance(vector, Sequence):
        raise EmbeddingDimensionError(expected_dim, None, context)

    actual = len(vector)
    if actual != expected_dim:
        raise EmbeddingDimensionError(expected_dim, actual, context)
    for i, value in enumerate(vector):
        if not _is_number(value):
            raise EmbeddingDimensionError(
                expected_dim,
                actual,
                context,
                detail=f"element [{i}] is not a number ({type(value).__name__})",
            )
        if not math.isfinite(value):
            raise EmbeddingDimensionError(
                expected_dim,
                actual,
                context,
                detail=f"element [{i}] is not finite ({value!r})",
            )
    return vector


def validate_embeddings(
    vectors: Any,
    *,
    expected_dim: int = EXPECTED_EMBEDDING_DIM,
    context: str = "embeddings",
) -> Any:
    """Validate a whole batch atomically and return it unchanged.

    Accepts a list/tuple of vectors or a 2-D NumPy array of shape
    ``(n, expected_dim)``.  The first bad vector raises with its index in
    the context (e.g. ``embeddings[3]``); because this runs before any
    upsert, no partial batch reaches Qdrant.
    """
    expected_dim = _check_expected_dim(expected_dim)

    shape = getattr(vectors, "shape", None)
    if shape is not None and getattr(vectors, "dtype", None) is not None:
        shape = tuple(shape)
        if len(shape) != 2:
            raise EmbeddingDimensionError(
                expected_dim,
                shape[-1] if shape else None,
                context,
                detail=f"batch array shape is {shape}, expected (n, {expected_dim})",
            )
        if shape[1] != expected_dim:
            raise EmbeddingDimensionError(
                expected_dim,
                int(shape[1]),
                context,
                detail=f"batch array shape is {shape}",
            )
        for row in range(shape[0]):
            validate_embedding(
                vectors[row],
                expected_dim=expected_dim,
                context=f"{context}[{row}]",
            )
        return vectors

    if vectors is None or isinstance(vectors, (str, bytes, bytearray, dict)):
        raise EmbeddingDimensionError(expected_dim, None, context)
    if not isinstance(vectors, Iterable):
        raise EmbeddingDimensionError(expected_dim, None, context)

    materialised: list[Any] = list(vectors)
    for i, vector in enumerate(materialised):
        validate_embedding(vector, expected_dim=expected_dim, context=f"{context}[{i}]")
    return materialised


def validate_query_vector(
    vector: Any,
    *,
    expected_dim: int = EXPECTED_EMBEDDING_DIM,
    context: str = "query vector",
) -> Any:
    """Validate a search/query vector (same contract as indexed vectors)."""
    return validate_embedding(vector, expected_dim=expected_dim, context=context)


def validate_points(
    points: Iterable[Any],
    *,
    expected_dim: int = EXPECTED_EMBEDDING_DIM,
    context: str = "points",
) -> list[Any]:
    """Validate Qdrant ``PointStruct``-like objects before upsert.

    Each point's ``.vector`` may be a flat vector or a dict of named
    vectors (``{"dense": [...]}``); every named vector is checked.  The
    point id is included in the error context when available.
    """
    expected_dim = _check_expected_dim(expected_dim)
    materialised = list(points)
    for i, point in enumerate(materialised):
        point_id = getattr(point, "id", None)
        label = f"{context}[{i}]" + (
            f" (id={point_id})" if point_id is not None else ""
        )
        vector = getattr(point, "vector", None)
        if isinstance(vector, dict):
            if not vector:
                raise EmbeddingDimensionError(
                    expected_dim, None, label, detail="named-vector dict is empty"
                )
            for name, named in vector.items():
                validate_embedding(
                    named,
                    expected_dim=expected_dim,
                    context=f"{label} vector {name!r}",
                )
        else:
            validate_embedding(vector, expected_dim=expected_dim, context=label)
    return materialised


def validate_collection_vector_size(
    vector_size: int,
    *,
    expected_dim: int = EXPECTED_EMBEDDING_DIM,
    context: str = "Qdrant collection",
) -> int:
    """Fail fast at startup if the collection size disagrees with the guard.

    Call next to ``ensure_collection(...)`` so a misconfigured collection
    is caught before the first lecture upload, not during it.
    """
    expected_dim = _check_expected_dim(expected_dim)
    if isinstance(vector_size, bool) or not isinstance(vector_size, int):
        raise EmbeddingDimensionError(expected_dim, None, context)
    if vector_size != expected_dim:
        raise EmbeddingDimensionError(expected_dim, vector_size, context)
    return vector_size


class EmbeddingDimensionGuard:
    """Stateful guard bound to one expected dimension (default 1024).

    Use one instance per collection and route every write/read through it::

        guard = EmbeddingDimensionGuard()            # 1024, BGE-M3
        guard.validate_batch(embeddings)             # after encode()
        guard.guarded_upsert(qdrant, collection, points)
        guard.guarded_search(qdrant, collection, query_vector)
    """

    def __init__(self, expected_dim: int = EXPECTED_EMBEDDING_DIM) -> None:
        self.expected_dim = _check_expected_dim(expected_dim)

    def validate(self, vector: Any, *, context: str = "embedding") -> Any:
        """Validate one embedding vector against the expected dimension."""
        return validate_embedding(
            vector, expected_dim=self.expected_dim, context=context
        )

    def validate_batch(self, vectors: Any, *, context: str = "embeddings") -> Any:
        """Validate a batch of embedding vectors."""
        return validate_embeddings(
            vectors, expected_dim=self.expected_dim, context=context
        )

    def validate_query(self, vector: Any, *, context: str = "query vector") -> Any:
        """Validate a query vector before searching."""
        return validate_query_vector(
            vector, expected_dim=self.expected_dim, context=context
        )

    def validate_points(
        self, points: Iterable[Any], *, context: str = "points"
    ) -> list[Any]:
        """Validate Qdrant points before upsert."""
        return validate_points(points, expected_dim=self.expected_dim, context=context)

    def check_collection(
        self, vector_size: int, *, context: str = "Qdrant collection"
    ) -> int:
        """Check a collection's configured vector size matches expectations."""
        return validate_collection_vector_size(
            vector_size, expected_dim=self.expected_dim, context=context
        )

    def guarded_upsert(
        self, qdrant_manager: Any, collection_name: str, points: Iterable[Any]
    ) -> Any:
        """Validate all points, then delegate to ``upsert_points``.

        If any point is invalid the manager is never called, so Qdrant
        sees either the whole valid batch or nothing.
        """
        checked = self.validate_points(points)
        return qdrant_manager.upsert_points(collection_name, checked)

    def guarded_search(
        self,
        qdrant_manager: Any,
        collection_name: str,
        query_vector: Any,
        **kwargs: Any,
    ) -> Any:
        """Validate the query vector, then delegate to ``search``."""
        self.validate_query(query_vector)
        return qdrant_manager.search(collection_name, query_vector, **kwargs)
