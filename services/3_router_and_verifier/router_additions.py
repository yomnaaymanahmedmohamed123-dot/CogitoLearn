"""Wiring facade: Service 3 additions (Mohamed El-Sayed — RAG/LLM;
Ammar — RAG linking per the hologram plan).

add05 mastery-aware reranking sits between retrieval and context
building; add13 citation checking gates generated claims against the
retrieved evidence spans (including the summarize_all path, which
previously skipped verification).
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional, Sequence

from common.additions_loader import load_addition

_SVC = "3_router_and_verifier"


def rerank_by_mastery(points: Sequence[Any], mastery_by_concept: Optional[Mapping[str, float]]):
    """add05: weak-concept evidence first. No profile -> original order."""
    if not points or not mastery_by_concept:
        return list(points)
    m = load_addition(_SVC, "add05_mastery_rerank", "mastery_rerank.py")
    profile = m.MasteryProfile(mastery=dict(mastery_by_concept))
    return m.rerank_points(list(points), profile)


def check_citations(claims: Iterable[Any], spans: Iterable[Any], **config_kwargs):
    """add13: every claim must cite a retrieved span, else it is rejected."""
    m = load_addition(_SVC, "add13_citation_checker", "citation_checker.py")
    config = m.CheckerConfig(**config_kwargs) if config_kwargs else None
    return m.CitationChecker(list(spans), config=config).check_claims(list(claims))
