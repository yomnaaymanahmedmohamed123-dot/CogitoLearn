"""Demo: python3 demo.py — shows before/after ordering with explanations."""

from types import SimpleNamespace

from mastery_rerank import MasteryProfile, MasteryReranker, RerankConfig


def make_point(
    chunk_id: int, score: float, concepts: list[str], text: str
) -> SimpleNamespace:
    """Fake Qdrant-like retrieval point for the demo."""
    return SimpleNamespace(
        score=score,
        payload={"chunk_id": chunk_id, "text": text, "concept_ids": concepts},
    )


points = [
    make_point(101, 0.91, ["loops"], "For/while loops recap..."),
    make_point(102, 0.87, ["recursion"], "Base case and recursive step..."),
    make_point(103, 0.84, ["graphs"], "BFS traversal order..."),
    make_point(104, 0.30, ["recursion"], "Off-topic mention (below floor)..."),
]
profile = MasteryProfile.from_mapping(
    {"loops": 0.95, "recursion": 0.10, "graphs": 0.40}
)

print("Before (relevance only):", [p.payload["chunk_id"] for p in points])
results = MasteryReranker(RerankConfig(top_k=3)).rerank(points, profile)
print("After  (mastery-aware) :", [r.chunk_id for r in results])
for r in results:
    print(
        f"  chunk {r.chunk_id}: score={r.final_score:.3f} "
        f"weakness={r.chunk_weakness:.2f} | {r.explanation}"
    )
