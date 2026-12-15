"""
Prerequisite Learning Path — topological ordering with cycle detection.
========================================================================
Addition ``add10`` for CogitoLearn (standalone; does not modify the original).

The existing ``learning_path/path_planner.py`` already topologically sorts
the PKG prerequisite DAG, but on a cycle it only raises a generic
``ValueError("Prerequisite graph contains a cycle")`` — the caller cannot
tell *which* concepts form the cycle, which mined edge is most likely wrong,
or what the minimal study path to one target concept is.  Mined prerequisite
edges (``prerequisite_miner.py``) can and do create cycles, so that gap is
operational, not cosmetic.

This module fills it, stdlib-only (no pydantic / networkx dependency), with
duck-typed adapters so it can consume the original ``PKGConcept`` / ``PKGEdge``
objects without importing them:

* :meth:`PrerequisiteGraph.find_cycles` — Tarjan SCC; returns each cycle as a
  concrete closed path (``["A", "B", "C", "A"]``), self-loops included.
* :class:`CycleError` — subclass of ``ValueError`` (backward compatible with
  the original planner's contract) carrying the offending ``.cycles``.
* :meth:`PrerequisiteGraph.suggest_cycle_repairs` — greedy feedback-arc
  heuristic: repeatedly drop the lowest-confidence edge inside a cycle until
  the graph is acyclic; returns the removals for human/miner review.
* :meth:`PrerequisiteGraph.topological_order` — Kahn with a heap, so the
  order is deterministic and can be biased by a per-concept ``priority``
  (e.g. lower BKT mastery first).
* :meth:`PrerequisiteGraph.learning_path` — minimal ordered path to one
  target: its unmastered ancestors plus the target, nothing unrelated.
* :meth:`PrerequisiteGraph.levels` — longest-path waves for parallel study.
* :meth:`PrerequisiteGraph.validate` — unknown endpoints, self-loops and
  duplicate edges reported instead of silently ignored.

Edge direction convention (same as the original): an edge ``src -> dst``
means *src is a prerequisite of dst* (``PREREQUISITE_OF``), so ``src`` must
be studied before ``dst``.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise

__all__ = [
    "Cycle",
    "CycleError",
    "Edge",
    "LearningPath",
    "PrerequisiteGraph",
    "ValidationReport",
]


@dataclass(frozen=True)
class Edge:
    """One prerequisite edge: ``src`` must be mastered before ``dst``."""

    src: str
    dst: str
    confidence: float = 1.0  # miner entailment_conf; used by cycle repair


@dataclass(frozen=True)
class Cycle:
    """A concrete directed cycle. ``path`` is closed: ``path[0] == path[-1]``."""

    path: tuple[str, ...]
    edges: tuple[Edge, ...]

    @property
    def nodes(self) -> set[str]:
        """Distinct concepts on this cycle (closing repeat removed)."""
        return set(self.path[:-1])

    def __str__(self) -> str:  # e.g. "A -> B -> C -> A"
        return " -> ".join(self.path)


class CycleError(ValueError):
    """Raised when an ordering is requested on a cyclic prerequisite graph.

    Subclasses ``ValueError`` so existing ``except ValueError`` handlers
    (the original planner's contract) keep working, while ``.cycles``
    exposes exactly which concepts/edges close each loop.
    """

    def __init__(self, cycles: Sequence[Cycle]) -> None:
        self.cycles: list[Cycle] = list(cycles)
        detail = "; ".join(str(c) for c in self.cycles) or "unknown cycle"
        super().__init__(f"Prerequisite graph contains a cycle: {detail}")


@dataclass
class ValidationReport:
    """Structural problems found by :meth:`PrerequisiteGraph.validate`."""

    unknown_endpoints: list[Edge] = field(default_factory=list)
    self_loops: list[Edge] = field(default_factory=list)
    duplicate_edges: list[Edge] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when the graph has no unknown endpoints, self-loops or duplicates."""
        return not (self.unknown_endpoints or self.self_loops or self.duplicate_edges)


@dataclass(frozen=True)
class LearningPath:
    """Minimal ordered study path to one target concept."""

    target: str
    steps: tuple[str, ...]  # unmastered ancestors + target, topo order
    already_mastered: tuple[str, ...]  # ancestors skipped as mastered
    waves: tuple[tuple[str, ...], ...]  # steps grouped for parallel study


class PrerequisiteGraph:
    """Directed prerequisite graph over concept ids (strings)."""

    def __init__(self, concepts: Iterable[str] = ()) -> None:
        self._concepts: set[str] = set(concepts)
        self._edges: dict[tuple[str, str], Edge] = {}
        self._duplicates: list[Edge] = []

    # ------------------------------------------------------------------ build
    def add_concept(self, concept_id: str) -> None:
        """Register a concept node (idempotent)."""
        self._concepts.add(concept_id)

    def add_prerequisite(
        self,
        prerequisite: str,
        concept: str,
        confidence: float = 1.0,
        *,
        strict: bool = False,
    ) -> Edge:
        """Add ``prerequisite -> concept``.

        With ``strict=True`` both endpoints must already be known concepts
        (raises ``KeyError`` otherwise); otherwise unknown endpoints are
        auto-registered — call :meth:`validate` afterwards if the concept
        set was meant to be closed.  Re-adding an existing pair keeps the
        higher confidence and is recorded as a duplicate for validation.
        """
        if strict:
            for cid in (prerequisite, concept):
                if cid not in self._concepts:
                    raise KeyError(f"unknown concept: {cid!r}")
        else:
            self._concepts.update((prerequisite, concept))
        edge = Edge(prerequisite, concept, float(confidence))
        key = (prerequisite, concept)
        if key in self._edges:
            self._duplicates.append(edge)
            if edge.confidence > self._edges[key].confidence:
                self._edges[key] = edge
            return self._edges[key]
        self._edges[key] = edge
        return edge

    def remove_edge(self, src: str, dst: str) -> bool:
        """Remove one prerequisite edge; True if it existed."""
        return self._edges.pop((src, dst), None) is not None

    @classmethod
    def from_edges(
        cls,
        edges: Iterable[object],
        concepts: Iterable[str] = (),
    ) -> PrerequisiteGraph:
        """Build from tuples ``(src, dst[, confidence])``, mappings with
        ``src``/``dst`` (or ``src_concept_id``/``dst_concept_id``) keys, or
        objects with those attributes (e.g. the original ``PKGEdge``)."""
        graph = cls(concepts)
        for item in edges:
            src, dst, conf = cls._coerce_edge(item)
            graph.add_prerequisite(src, dst, conf)
        return graph

    @classmethod
    def from_pkg(
        cls, concepts: Iterable[object], edges: Iterable[object]
    ) -> PrerequisiteGraph:
        """Adapter for the original PKG objects (duck-typed, no import).

        Concepts need ``concept_id``; edges need ``src_concept_id`` /
        ``dst_concept_id`` and optionally ``relation_type`` (only
        ``PREREQUISITE_OF`` is kept when present) and ``entailment_conf``.
        """
        graph = cls(str(getattr(c, "concept_id", c)) for c in concepts)
        for e in edges:
            relation = getattr(e, "relation_type", None)
            if (
                relation is not None
                and str(getattr(relation, "value", relation)) != "PREREQUISITE_OF"
            ):
                continue
            graph.add_prerequisite(
                str(e.src_concept_id),
                str(e.dst_concept_id),
                float(getattr(e, "entailment_conf", 1.0)),
            )
        return graph

    @staticmethod
    def _coerce_edge(item: object) -> tuple[str, str, float]:
        if isinstance(item, Edge):
            return item.src, item.dst, item.confidence
        if isinstance(item, Mapping):
            src = item.get("src", item.get("src_concept_id"))
            dst = item.get("dst", item.get("dst_concept_id"))
            conf = item.get("confidence", item.get("entailment_conf", 1.0))
            return str(src), str(dst), float(conf)
        if isinstance(item, (tuple, list)):
            return str(item[0]), str(item[1]), float(item[2]) if len(item) > 2 else 1.0
        conf = getattr(item, "confidence", getattr(item, "entailment_conf", 1.0))
        src = getattr(item, "src", getattr(item, "src_concept_id", None))
        dst = getattr(item, "dst", getattr(item, "dst_concept_id", None))
        return str(src), str(dst), float(conf)

    # --------------------------------------------------------------- accessors
    @property
    def concepts(self) -> set[str]:
        """Copy of all registered concept ids."""
        return set(self._concepts)

    @property
    def edges(self) -> list[Edge]:
        """All prerequisite edges, sorted by (src, dst)."""
        return sorted(self._edges.values(), key=lambda e: (e.src, e.dst))

    def prerequisites_of(self, concept: str) -> list[str]:
        """Direct prerequisites of ``concept`` (sorted)."""
        return sorted(s for (s, d) in self._edges if d == concept)

    def dependents_of(self, concept: str) -> list[str]:
        """Direct dependents of ``concept`` (sorted)."""
        return sorted(d for (s, d) in self._edges if s == concept)

    def _adjacency(self, nodes: set[str] | None = None) -> dict[str, list[str]]:
        adj: dict[str, list[str]] = {c: [] for c in (nodes or self._concepts)}
        for src, dst in self._edges:
            if src in adj and dst in adj:
                adj[src].append(dst)
        for lst in adj.values():
            lst.sort()
        return adj

    def _require(self, concept: str) -> None:
        if concept not in self._concepts:
            raise KeyError(f"unknown concept: {concept!r}")

    # --------------------------------------------------------------- validation
    def validate(self, known_concepts: Iterable[str] | None = None) -> ValidationReport:
        """Report self-loops, duplicates, and (if ``known_concepts`` is
        given) edges touching concepts outside that closed set."""
        known = set(known_concepts) if known_concepts is not None else None
        report = ValidationReport(duplicate_edges=list(self._duplicates))
        for edge in self.edges:
            if edge.src == edge.dst:
                report.self_loops.append(edge)
            if known is not None and (edge.src not in known or edge.dst not in known):
                report.unknown_endpoints.append(edge)
        return report

    # ------------------------------------------------------------ cycle finding
    def find_cycles(self) -> list[Cycle]:
        """All cycles, one concrete closed path per strongly connected
        component (size > 1) plus every self-loop.  Empty list == DAG."""
        adj = self._adjacency()
        cycles: list[Cycle] = []
        for scc in self._strongly_connected_components(adj):
            if len(scc) == 1:
                node = next(iter(scc))
                if node in adj[node]:  # self-loop
                    cycles.append(Cycle((node, node), (self._edges[(node, node)],)))
                continue
            path = self._cycle_path_within(scc, adj)
            edges = tuple(self._edges[pair] for pair in pairwise(path))
            cycles.append(Cycle(tuple(path), edges))
        return sorted(cycles, key=lambda c: c.path)

    def is_acyclic(self) -> bool:
        """True when the prerequisite graph contains no cycle."""
        return not self.find_cycles()

    @staticmethod
    def _strongly_connected_components(adj: dict[str, list[str]]) -> list[set[str]]:
        """Iterative Tarjan SCC (no recursion limit on long concept chains)."""
        index: dict[str, int] = {}
        low: dict[str, int] = {}
        on_stack: set[str] = set()
        stack: list[str] = []
        result: list[set[str]] = []
        counter = 0
        for root in sorted(adj):
            if root in index:
                continue
            work: list[tuple[str, int]] = [(root, 0)]
            while work:
                node, child_i = work[-1]
                if child_i == 0:
                    index[node] = low[node] = counter
                    counter += 1
                    stack.append(node)
                    on_stack.add(node)
                descended = False
                neighbours = adj[node]
                while child_i < len(neighbours):
                    nxt = neighbours[child_i]
                    child_i += 1
                    if nxt not in index:
                        work[-1] = (node, child_i)
                        work.append((nxt, 0))
                        descended = True
                        break
                    if nxt in on_stack:
                        low[node] = min(low[node], index[nxt])
                if descended:
                    continue
                work.pop()
                if work:  # propagate low-link to parent
                    parent = work[-1][0]
                    low[parent] = min(low[parent], low[node])
                if low[node] == index[node]:
                    scc: set[str] = set()
                    while True:
                        member = stack.pop()
                        on_stack.discard(member)
                        scc.add(member)
                        if member == node:
                            break
                    result.append(scc)
        return result

    @staticmethod
    def _cycle_path_within(scc: set[str], adj: dict[str, list[str]]) -> list[str]:
        """Extract one concrete closed cycle inside an SCC via DFS."""
        start = min(scc)
        path: list[str] = [start]
        on_path: set[str] = {start}
        work: list[tuple[str, int]] = [(start, 0)]
        while work:
            node, child_i = work[-1]
            neighbours = [n for n in adj[node] if n in scc]
            if child_i >= len(neighbours):
                work.pop()
                path.pop()
                on_path.discard(node)
                continue
            work[-1] = (node, child_i + 1)
            nxt = neighbours[child_i]
            if nxt == start and len(path) > 1:
                return path + [start]
            if nxt not in on_path:
                path.append(nxt)
                on_path.add(nxt)
                work.append((nxt, 0))
        raise AssertionError("SCC of size > 1 must contain a cycle")  # unreachable

    def suggest_cycle_repairs(self) -> list[Edge]:
        """Greedy feedback-arc heuristic on a copy: repeatedly remove the
        lowest-confidence edge participating in a cycle until acyclic.
        Returns the suggested removals (graph itself is not mutated) —
        typically the miner's weakest ``PREREQUISITE_OF`` guesses."""
        clone = PrerequisiteGraph(self._concepts)
        clone._edges = dict(self._edges)
        removals: list[Edge] = []
        while True:
            cycles = clone.find_cycles()
            if not cycles:
                return removals
            candidates = {e for cycle in cycles for e in cycle.edges}
            weakest = min(candidates, key=lambda e: (e.confidence, e.src, e.dst))
            clone.remove_edge(weakest.src, weakest.dst)
            removals.append(weakest)

    # ---------------------------------------------------------------- ordering
    def topological_order(
        self,
        nodes: Iterable[str] | None = None,
        priority: Mapping[str, float] | None = None,
    ) -> list[str]:
        """Kahn topological order (prerequisites first), deterministic.

        ``nodes`` restricts to an induced subgraph.  ``priority`` biases
        tie-breaking among simultaneously-ready concepts (lower first,
        then concept id) — e.g. pass BKT mastery so weaker concepts are
        scheduled earlier.  Raises :class:`CycleError` naming the cycle(s).
        """
        node_set = set(nodes) if nodes is not None else set(self._concepts)
        unknown = node_set - self._concepts
        if unknown:
            raise KeyError(f"unknown concept(s): {sorted(unknown)!r}")
        adj = self._adjacency(node_set)
        indegree = {c: 0 for c in node_set}
        for dsts in adj.values():
            for dst in dsts:
                indegree[dst] += 1
        prio = priority or {}
        heap: list[tuple[float, str]] = [
            (float(prio.get(c, 0.0)), c) for c in node_set if indegree[c] == 0
        ]
        heapq.heapify(heap)
        order: list[str] = []
        while heap:
            _, node = heapq.heappop(heap)
            order.append(node)
            for dst in adj[node]:
                indegree[dst] -= 1
                if indegree[dst] == 0:
                    heapq.heappush(heap, (float(prio.get(dst, 0.0)), dst))
        if len(order) != len(node_set):
            stuck = node_set - set(order)
            sub = PrerequisiteGraph(stuck)
            sub._edges = {
                k: v for k, v in self._edges.items() if k[0] in stuck and k[1] in stuck
            }
            raise CycleError(sub.find_cycles())
        return order

    def levels(self, nodes: Iterable[str] | None = None) -> list[list[str]]:
        """Longest-path waves: wave *k* holds concepts whose deepest
        prerequisite chain has length *k*; a wave can be studied in parallel."""
        order = self.topological_order(nodes)
        depth: dict[str, int] = {}
        node_set = set(order)
        for node in order:
            prereqs = [p for p in self.prerequisites_of(node) if p in node_set]
            depth[node] = 0 if not prereqs else 1 + max(depth[p] for p in prereqs)
        waves: list[list[str]] = []
        for node in order:
            while len(waves) <= depth[node]:
                waves.append([])
            waves[depth[node]].append(node)
        return [sorted(w) for w in waves]

    # ------------------------------------------------------------ reachability
    def ancestors(self, concept: str) -> set[str]:
        """All transitive prerequisites of ``concept`` (excluding itself)."""
        self._require(concept)
        seen: set[str] = set()
        frontier = self.prerequisites_of(concept)
        while frontier:
            node = frontier.pop()
            if node not in seen:
                seen.add(node)
                frontier.extend(self.prerequisites_of(node))
        seen.discard(concept)  # only reachable via a cycle
        return seen

    def descendants(self, concept: str) -> set[str]:
        """All concepts that (transitively) depend on ``concept``."""
        self._require(concept)
        seen: set[str] = set()
        frontier = self.dependents_of(concept)
        while frontier:
            node = frontier.pop()
            if node not in seen:
                seen.add(node)
                frontier.extend(self.dependents_of(node))
        seen.discard(concept)
        return seen

    def ready_frontier(self, mastered: Iterable[str]) -> list[str]:
        """Unmastered concepts whose prerequisites are all mastered."""
        done = set(mastered)
        return sorted(
            c
            for c in self._concepts - done
            if all(p in done for p in self.prerequisites_of(c))
        )

    # ------------------------------------------------------------ learning path
    def learning_path(
        self,
        target: str,
        mastered: Iterable[str] = (),
        mastery_map: Mapping[str, float] | None = None,
        mastery_gate: float = 0.65,
        priority: Mapping[str, float] | None = None,
    ) -> LearningPath:
        """Minimal ordered path to ``target``.

        Includes only the target's ancestors that are not yet mastered
        (via ``mastered`` set and/or ``mastery_map`` >= ``mastery_gate``,
        default matching the original ``PATH_MASTERY_GATE``) plus the
        target itself; unrelated concepts never appear.  A cycle inside
        the required subgraph raises :class:`CycleError`; a cycle elsewhere
        in the graph does not block this path.
        """
        self._require(target)
        done = set(mastered)
        if mastery_map:
            done |= {c for c, m in mastery_map.items() if m >= mastery_gate}
        required_ancestors = self.ancestors(target)
        skipped = tuple(sorted(required_ancestors & done))
        needed = (required_ancestors - done) | (
            {target} if target not in done else set()
        )
        if not needed:
            return LearningPath(target, (), skipped, ())
        steps = tuple(self.topological_order(needed, priority=priority))
        waves = tuple(tuple(w) for w in self.levels(needed))
        return LearningPath(target, steps, skipped, waves)
