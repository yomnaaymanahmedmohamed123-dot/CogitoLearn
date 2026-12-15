"""Pytest suite for the Embedding Dimension Guard (addition 08).

Run from this directory:

    python -m pytest test_embedding_guard.py -v

The centrepiece is the regression test for the historical ingestion
failure: a 768-dimensional vector reaching a 1024-dimensional Qdrant
collection must be rejected locally, before Qdrant is ever called.
"""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from embedding_guard import (
    EXPECTED_EMBEDDING_DIM,
    EmbeddingDimensionError,
    EmbeddingDimensionGuard,
    validate_collection_vector_size,
    validate_embedding,
    validate_embeddings,
    validate_points,
    validate_query_vector,
)

DIM = EXPECTED_EMBEDDING_DIM


def vec(dim=DIM, value=0.01):
    return [value] * dim


class FakeQdrantManager:
    """Records calls so tests can prove Qdrant was never touched."""

    def __init__(self):
        self.upsert_calls = []
        self.search_calls = []

    def upsert_points(self, collection_name, points):
        self.upsert_calls.append((collection_name, points))
        return "upserted"

    def search(self, collection_name, query_vector, **kwargs):
        self.search_calls.append((collection_name, query_vector, kwargs))
        return ["hit"]


# --------------------------------------------------------------------------
# Accepting valid 1024-dimensional vectors
# --------------------------------------------------------------------------


def test_expected_dim_is_bge_m3_1024():
    assert EXPECTED_EMBEDDING_DIM == 1024


def test_accepts_1024_list_unchanged():
    vector = vec()
    assert validate_embedding(vector) is vector


def test_accepts_1024_tuple_and_ints():
    assert validate_embedding(tuple([0] * DIM)) is not None
    assert validate_embedding([1] * DIM) is not None


def test_accepts_1024_numpy_array():
    np = pytest.importorskip("numpy")
    array = np.zeros(DIM, dtype=np.float32)
    assert validate_embedding(array) is array


def test_accepts_1024_batch_and_numpy_batch():
    batch = [vec(), vec(), vec()]
    assert validate_embeddings(batch) == batch
    np = pytest.importorskip("numpy")
    array = np.zeros((3, DIM), dtype=np.float64)
    assert validate_embeddings(array) is array


def test_empty_batch_is_valid():
    assert validate_embeddings([]) == []


# --------------------------------------------------------------------------
# The 768 regression and other wrong dimensions
# --------------------------------------------------------------------------


def test_regression_768_vector_is_rejected():
    """Historical bug: 768-dim embeddings vs a 1024-dim Qdrant collection."""
    with pytest.raises(EmbeddingDimensionError) as excinfo:
        validate_embedding(vec(768), context="chunk[0]")
    error = excinfo.value
    assert error.expected == 1024
    assert error.actual == 768
    assert "768" in str(error)
    assert "1024" in str(error)
    assert "chunk[0]" in str(error)


@pytest.mark.parametrize("dim", [0, 1, 384, 767, 769, 1023, 1025, 2048])
def test_rejects_every_non_1024_dimension(dim):
    with pytest.raises(EmbeddingDimensionError) as excinfo:
        validate_embedding(vec(dim))
    assert excinfo.value.actual == dim


def test_batch_rejection_names_the_bad_index():
    batch = [vec(), vec(), vec(768), vec()]
    with pytest.raises(EmbeddingDimensionError) as excinfo:
        validate_embeddings(batch, context="embeddings")
    assert excinfo.value.actual == 768
    assert "embeddings[2]" in str(excinfo.value)


def test_numpy_batch_with_768_columns_is_rejected():
    np = pytest.importorskip("numpy")
    with pytest.raises(EmbeddingDimensionError) as excinfo:
        validate_embeddings(np.zeros((4, 768), dtype=np.float32))
    assert excinfo.value.actual == 768


def test_query_vector_768_is_rejected():
    with pytest.raises(EmbeddingDimensionError):
        validate_query_vector(vec(768))


# --------------------------------------------------------------------------
# Malformed vectors (must fail locally, not inside Qdrant)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [None, "x" * DIM, b"\x00" * DIM, 0.5, {"a": 1}])
def test_rejects_non_vectors(bad):
    with pytest.raises(EmbeddingDimensionError):
        validate_embedding(bad)


def test_rejects_nested_and_non_numeric_and_bool_elements():
    nested = vec()
    nested[10] = [0.1, 0.2]
    with pytest.raises(EmbeddingDimensionError):
        validate_embedding(nested)

    text = vec()
    text[0] = "0.1"
    with pytest.raises(EmbeddingDimensionError):
        validate_embedding(text)

    boolean = vec()
    boolean[0] = True
    with pytest.raises(EmbeddingDimensionError):
        validate_embedding(boolean)


@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_rejects_non_finite_elements(bad_value):
    vector = vec()
    vector[5] = bad_value
    with pytest.raises(EmbeddingDimensionError):
        validate_embedding(vector)


def test_rejects_2d_numpy_array_even_with_1024_columns():
    np = pytest.importorskip("numpy")
    with pytest.raises(EmbeddingDimensionError):
        validate_embedding(np.zeros((1, DIM), dtype=np.float32))


def test_error_is_a_value_error():
    assert issubclass(EmbeddingDimensionError, ValueError)


# --------------------------------------------------------------------------
# Points / Qdrant boundary: nothing reaches Qdrant on failure
# --------------------------------------------------------------------------


def test_validate_points_accepts_flat_and_named_vectors():
    points = [
        SimpleNamespace(id="a", vector=vec()),
        SimpleNamespace(id="b", vector={"dense": vec()}),
    ]
    assert validate_points(points) == points


def test_validate_points_rejects_768_and_names_point_id():
    points = [SimpleNamespace(id="lec-1-chunk-7", vector=vec(768))]
    with pytest.raises(EmbeddingDimensionError) as excinfo:
        validate_points(points)
    assert "lec-1-chunk-7" in str(excinfo.value)


def test_validate_points_rejects_bad_named_vector_and_empty_dict():
    with pytest.raises(EmbeddingDimensionError):
        validate_points([SimpleNamespace(id="x", vector={"dense": vec(384)})])
    with pytest.raises(EmbeddingDimensionError):
        validate_points([SimpleNamespace(id="x", vector={})])


def test_guarded_upsert_calls_qdrant_only_for_valid_batch():
    guard = EmbeddingDimensionGuard()
    qdrant = FakeQdrantManager()
    points = [SimpleNamespace(id="a", vector=vec())]
    assert guard.guarded_upsert(qdrant, "academic_lectures", points) == "upserted"
    assert len(qdrant.upsert_calls) == 1


def test_guarded_upsert_never_calls_qdrant_for_768_batch():
    """Atomicity: one 768 chunk blocks the whole batch before Qdrant."""
    guard = EmbeddingDimensionGuard()
    qdrant = FakeQdrantManager()
    points = [
        SimpleNamespace(id="good", vector=vec()),
        SimpleNamespace(id="bad", vector=vec(768)),
    ]
    with pytest.raises(EmbeddingDimensionError):
        guard.guarded_upsert(qdrant, "academic_lectures", points)
    assert qdrant.upsert_calls == []


def test_guarded_search_validates_query_before_qdrant():
    guard = EmbeddingDimensionGuard()
    qdrant = FakeQdrantManager()
    assert guard.guarded_search(qdrant, "academic_lectures", vec(), limit=3) == ["hit"]
    with pytest.raises(EmbeddingDimensionError):
        guard.guarded_search(qdrant, "academic_lectures", vec(768))
    assert len(qdrant.search_calls) == 1


# --------------------------------------------------------------------------
# Collection configuration + guard configuration
# --------------------------------------------------------------------------


def test_collection_size_must_match_guard():
    assert validate_collection_vector_size(1024) == 1024
    with pytest.raises(EmbeddingDimensionError) as excinfo:
        validate_collection_vector_size(768)
    assert excinfo.value.actual == 768


def test_custom_expected_dim_for_a_768_deployment():
    """Configurability: a deployment whose contract really is 768 can say so
    explicitly in one place instead of silently mixing dimensions."""
    guard = EmbeddingDimensionGuard(expected_dim=768)
    assert guard.validate(vec(768)) is not None
    with pytest.raises(EmbeddingDimensionError):
        guard.validate(vec(1024))


@pytest.mark.parametrize("bad_dim", [0, -1024, 1024.0, "1024", True, None])
def test_invalid_expected_dim_is_rejected(bad_dim):
    with pytest.raises(ValueError):
        EmbeddingDimensionGuard(expected_dim=bad_dim)
    with pytest.raises(ValueError):
        validate_embedding(vec(), expected_dim=bad_dim)
