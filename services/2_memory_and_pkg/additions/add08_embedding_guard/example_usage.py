"""Runnable demo: the 768 regression is stopped before Qdrant is touched.

    python3 example_usage.py

Uses a fake Qdrant manager, so no server, model or extra package is needed.
"""

from types import SimpleNamespace

from embedding_guard import EmbeddingDimensionError, EmbeddingDimensionGuard


class FakeQdrantManager:
    """Stands in for Service 2's QdrantManager; records every call."""

    def __init__(self) -> None:
        self.upsert_calls = []

    def upsert_points(self, collection_name, points):
        """Record the call instead of talking to a real Qdrant."""
        self.upsert_calls.append((collection_name, points))
        return "ok"


def main() -> None:
    """Demo: a good 1024-dim upsert passes, a wrong-dim one is refused."""
    guard = EmbeddingDimensionGuard()  # expects BGE-M3's 1024 dimensions
    qdrant = FakeQdrantManager()

    good = [SimpleNamespace(id="chunk-1", vector=[0.01] * 1024)]
    print("1024-dim upsert ->", guard.guarded_upsert(qdrant, "academic_lectures", good))

    # The historical bug: a 768-dim embedder feeding a 1024-dim collection.
    bad = [SimpleNamespace(id="chunk-2", vector=[0.01] * 768)]
    try:
        guard.guarded_upsert(qdrant, "academic_lectures", bad)
    except EmbeddingDimensionError as exc:
        print("768-dim upsert  -> rejected locally:", exc)

    print(
        "Qdrant upsert calls:",
        len(qdrant.upsert_calls),
        "(the 768 batch never reached it)",
    )
    assert len(qdrant.upsert_calls) == 1


if __name__ == "__main__":
    main()
