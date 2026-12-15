"""Runnable demo: mined prerequisite edges, one weak cycle, one target path.

Run:  python3 example.py
"""

from prereq_path import CycleError, PrerequisiteGraph

# Edges in the style of services/2_memory_and_pkg/.../prerequisite_miner.py,
# plus one weak mined back-edge that closes a cycle.
graph = PrerequisiteGraph.from_edges(
    [
        ("tokenization", "stemming", 0.95),
        ("tokenization", "lemmatization", 0.95),
        ("tokenization", "bag_of_words", 0.95),
        ("bag_of_words", "tf_idf", 0.95),
        ("tokenization", "n_gram", 0.95),
        ("tf_idf", "tokenization", 0.38),  # <-- bad mined edge: creates a cycle
    ]
)

print("cycles:", [str(c) for c in graph.find_cycles()])
try:
    graph.topological_order()
except CycleError as exc:
    print("ordering blocked:", exc)

repairs = graph.suggest_cycle_repairs()
print("suggested removals:", [(e.src, e.dst, e.confidence) for e in repairs])
for edge in repairs:
    graph.remove_edge(edge.src, edge.dst)

print("topological order:", graph.topological_order())
print("parallel waves:   ", graph.levels())
path = graph.learning_path("tf_idf", mastery_map={"tokenization": 0.92})
print("path to tf_idf (tokenization mastered):", path.steps)
print("ready frontier after tokenization:", graph.ready_frontier({"tokenization"}))
