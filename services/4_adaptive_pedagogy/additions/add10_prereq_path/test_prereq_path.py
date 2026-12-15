"""Tests for add10: Prerequisite Learning Path (topo order + cycle detection)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from prereq_path import CycleError, PrerequisiteGraph


@pytest.fixture
def chain():
    # tokenization -> stemming -> tf_idf, plus independent n_gram branch
    return PrerequisiteGraph.from_edges(
        [
            ("tokenization", "stemming"),
            ("stemming", "tf_idf"),
            ("tokenization", "n_gram"),
        ]
    )


# --------------------------------------------------------------- ordering
def test_topological_order_respects_every_edge(chain):
    order = chain.topological_order()
    pos = {c: i for i, c in enumerate(order)}
    for e in chain.edges:
        assert pos[e.src] < pos[e.dst]
    assert set(order) == chain.concepts


def test_topological_order_is_deterministic():
    g = PrerequisiteGraph.from_edges([("b", "d"), ("a", "d"), ("c", "d")])
    assert g.topological_order() == ["a", "b", "c", "d"]
    assert g.topological_order() == g.topological_order()


def test_priority_biases_ready_concepts():
    g = PrerequisiteGraph.from_edges([("a", "c"), ("b", "c")])
    # weaker mastery (lower priority value) scheduled first
    assert g.topological_order(priority={"a": 0.9, "b": 0.1}) == ["b", "a", "c"]


def test_diamond_levels_are_parallel_waves():
    g = PrerequisiteGraph.from_edges([("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")])
    assert g.levels() == [["a"], ["b", "c"], ["d"]]


def test_empty_and_single_concept():
    assert PrerequisiteGraph().topological_order() == []
    g = PrerequisiteGraph(["only"])
    assert g.topological_order() == ["only"]
    assert g.find_cycles() == [] and g.is_acyclic()


# ---------------------------------------------------------- cycle detection
def test_cycle_is_named_concretely():
    g = PrerequisiteGraph.from_edges([("a", "b"), ("b", "c"), ("c", "a"), ("c", "d")])
    cycles = g.find_cycles()
    assert len(cycles) == 1
    assert cycles[0].nodes == {"a", "b", "c"}
    assert cycles[0].path[0] == cycles[0].path[-1]  # closed path
    assert not g.is_acyclic()


def test_topological_order_raises_cycle_error_with_path():
    g = PrerequisiteGraph.from_edges([("x", "y"), ("y", "x")])
    with pytest.raises(CycleError) as exc:
        g.topological_order()
    assert exc.value.cycles[0].nodes == {"x", "y"}
    assert "x" in str(exc.value) and "y" in str(exc.value)


def test_cycle_error_is_value_error_for_backward_compat():
    # original path_planner raises ValueError on cycles; handlers must keep working
    g = PrerequisiteGraph.from_edges([("x", "y"), ("y", "x")])
    with pytest.raises(ValueError):
        g.topological_order()


def test_self_loop_is_a_cycle():
    g = PrerequisiteGraph.from_edges([("a", "a"), ("a", "b")])
    cycles = g.find_cycles()
    assert [c.path for c in cycles] == [("a", "a")]
    with pytest.raises(CycleError):
        g.topological_order()


def test_two_disjoint_cycles_both_reported():
    g = PrerequisiteGraph.from_edges(
        [("a", "b"), ("b", "a"), ("p", "q"), ("q", "r"), ("r", "p"), ("b", "p")]
    )
    found = {frozenset(c.nodes) for c in g.find_cycles()}
    assert found == {frozenset({"a", "b"}), frozenset({"p", "q", "r"})}


def test_cycle_repair_drops_weakest_edge_and_restores_dag():
    g = PrerequisiteGraph.from_edges(
        [
            ("a", "b", 0.95),
            ("b", "c", 0.90),
            ("c", "a", 0.40),  # weak back-edge
        ]
    )
    removals = g.suggest_cycle_repairs()
    assert [(e.src, e.dst) for e in removals] == [("c", "a")]
    assert not g.is_acyclic()  # suggestion must not mutate the graph
    for e in removals:
        g.remove_edge(e.src, e.dst)
    assert g.topological_order() == ["a", "b", "c"]


def test_cycle_repair_on_dag_suggests_nothing(chain):
    assert chain.suggest_cycle_repairs() == []


# ------------------------------------------------------------ learning path
def test_learning_path_is_minimal_and_ordered(chain):
    path = chain.learning_path("tf_idf")
    assert path.steps == ("tokenization", "stemming", "tf_idf")
    assert "n_gram" not in path.steps  # unrelated branch excluded
    assert path.waves == (("tokenization",), ("stemming",), ("tf_idf",))


def test_learning_path_skips_mastered_ancestors(chain):
    path = chain.learning_path("tf_idf", mastered={"tokenization"})
    assert path.steps == ("stemming", "tf_idf")
    assert path.already_mastered == ("tokenization",)


def test_learning_path_uses_mastery_map_and_gate(chain):
    path = chain.learning_path(
        "tf_idf", mastery_map={"tokenization": 0.9, "stemming": 0.3}, mastery_gate=0.65
    )
    assert path.steps == ("stemming", "tf_idf")


def test_learning_path_target_already_mastered_is_empty(chain):
    path = chain.learning_path(
        "tf_idf", mastered={"tokenization", "stemming", "tf_idf"}
    )
    assert path.steps == () and path.waves == ()


def test_learning_path_unknown_target_raises(chain):
    with pytest.raises(KeyError):
        chain.learning_path("does_not_exist")


def test_cycle_elsewhere_does_not_block_path():
    g = PrerequisiteGraph.from_edges(
        [("a", "b"), ("x", "y"), ("y", "x")]
    )  # cycle only in x/y branch
    assert g.learning_path("b").steps == ("a", "b")
    with pytest.raises(CycleError):
        g.learning_path("x")


# -------------------------------------------------------------- reachability
def test_ancestors_descendants_and_frontier(chain):
    assert chain.ancestors("tf_idf") == {"tokenization", "stemming"}
    assert chain.descendants("tokenization") == {"stemming", "tf_idf", "n_gram"}
    assert chain.ready_frontier(mastered=set()) == ["tokenization"]
    assert chain.ready_frontier(mastered={"tokenization"}) == ["n_gram", "stemming"]


# ---------------------------------------------------------------- validation
def test_validate_reports_self_loop_duplicate_unknown():
    g = PrerequisiteGraph(["a", "b"])
    g.add_prerequisite("a", "b")
    g.add_prerequisite("a", "b")  # duplicate
    g.add_prerequisite("a", "a")  # self-loop
    g.add_prerequisite("ghost", "b")  # outside the closed concept set
    report = g.validate(known_concepts=["a", "b"])
    assert not report.ok
    assert [(e.src, e.dst) for e in report.duplicate_edges] == [("a", "b")]
    assert [(e.src, e.dst) for e in report.self_loops] == [("a", "a")]
    assert [(e.src, e.dst) for e in report.unknown_endpoints] == [("ghost", "b")]


def test_strict_add_rejects_unknown_endpoint():
    g = PrerequisiteGraph(["a"])
    with pytest.raises(KeyError):
        g.add_prerequisite("a", "missing", strict=True)


def test_duplicate_edge_keeps_higher_confidence():
    g = PrerequisiteGraph.from_edges([("a", "b", 0.5), ("a", "b", 0.9)])
    assert len(g.edges) == 1 and g.edges[0].confidence == 0.9


# ------------------------------------------------------------------ adapters
def test_from_pkg_duck_typed_objects_filters_relation():
    concepts = [SimpleNamespace(concept_id=c) for c in ("a", "b", "c")]
    edges = [
        SimpleNamespace(
            src_concept_id="a",
            dst_concept_id="b",
            relation_type=SimpleNamespace(value="PREREQUISITE_OF"),
            entailment_conf=0.9,
        ),
        SimpleNamespace(
            src_concept_id="b",
            dst_concept_id="c",
            relation_type=SimpleNamespace(value="RELATED_TO"),
            entailment_conf=0.9,
        ),
    ]
    g = PrerequisiteGraph.from_pkg(concepts, edges)
    assert [(e.src, e.dst, e.confidence) for e in g.edges] == [("a", "b", 0.9)]
    assert g.concepts == {"a", "b", "c"}


def test_from_edges_accepts_mappings():
    g = PrerequisiteGraph.from_edges(
        [{"src_concept_id": "a", "dst_concept_id": "b", "entailment_conf": 0.7}]
    )
    assert g.topological_order() == ["a", "b"]
    assert g.edges[0].confidence == 0.7


def test_long_chain_no_recursion_limit():
    n = 5000
    g = PrerequisiteGraph.from_edges([(f"c{i}", f"c{i + 1}") for i in range(n)])
    order = g.topological_order()
    assert order[0] == "c0" and order[-1] == f"c{n}"
    assert g.find_cycles() == []
