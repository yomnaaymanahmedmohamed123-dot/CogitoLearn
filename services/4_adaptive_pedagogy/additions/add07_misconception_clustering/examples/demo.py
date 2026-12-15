"""Runnable demo: cluster a small class's wrong answers.

Run from the addition folder:
    python3 examples/demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from misconception_clustering import (
    WrongAnswer,
    cluster_wrong_answers,
    evaluate_clustering,
    suggest_patterns,
)

ANSWERS = [
    WrongAnswer(
        "a1", "النموذج يحفظ بيانات التدريب ولا يعمم على بيانات جديدة", student_id="s1"
    ),
    WrongAnswer(
        "a2", "النموذج يحفظ بيانات التدريب حفظا كاملا ولا يعمم ابدا", student_id="s2"
    ),
    WrongAnswer(
        "a3",
        "حفظ بيانات التدريب يمنع النموذج من التعميم على بيانات جديدة",
        student_id="s3",
    ),
    WrongAnswer("b1", "زيادة عدد الطبقات تجعل النموذج اسرع دائما", student_id="s4"),
    WrongAnswer(
        "b2", "كلما زاد عدد الطبقات اصبح النموذج اسرع في التدريب", student_id="s5"
    ),
    WrongAnswer(
        "c1",
        "الدقة العالية تعني ان النموذج ممتاز حتى مع بيانات غير متوازنة",
        student_id="s6",
    ),
    WrongAnswer(
        "c2",
        "اذا كانت الدقة عالية فالنموذج ممتاز رغم البيانات غير المتوازنة",
        student_id="s7",
    ),
    WrongAnswer("d1", "التعلم العميق يحتاج بطاقة رسومية قوية فقط", student_id="s8"),
]

# Stand-in prototypes; in production build these from PATTERN_LIBRARY via
# pattern_prototypes_from_library() — see README "الاندماج".
PROTOTYPES = {
    "MEMORISATION": "يحفظ النموذج بيانات التدريب ولا يعمم على بيانات جديدة",
    "LAYERS_SPEED": "زيادة عدد الطبقات تجعل النموذج اسرع",
    "ACCURACY_IMBALANCE": "الدقة العالية مع بيانات غير متوازنة لا تعني نموذجا ممتازا",
}

GOLD = {
    "a1": "mem",
    "a2": "mem",
    "a3": "mem",
    "b1": "layers",
    "b2": "layers",
    "c1": "acc",
    "c2": "acc",
    "d1": "gpu",
}


def main() -> None:
    """Cluster the demo wrong answers and print pattern suggestions."""
    result = cluster_wrong_answers(ANSWERS, threshold=0.20)
    suggestions = {
        s.cluster_id: s for s in suggest_patterns(result, ANSWERS, PROTOTYPES)
    }

    for cluster in result.clusters:
        suggestion = suggestions[cluster.cluster_id]
        print(
            f"{cluster.cluster_id}: size={cluster.size} "
            f"cohesion={cluster.cohesion:.3f} "
            f"members={list(cluster.member_ids)}"
        )
        print(f"   representative: {cluster.representative_text}")
        print(f"   top_terms: {'، '.join(cluster.top_terms)}")
        print(
            f"   suggested_pattern: {suggestion.pattern_id} "
            f"(score={suggestion.score:.3f})"
        )

    scores = evaluate_clustering(result, GOLD)
    print(
        f"\npairwise F1 vs gold: {scores['pairwise_f1']:.3f} "
        f"(P={scores['pairwise_precision']:.3f}, "
        f"R={scores['pairwise_recall']:.3f})"
    )


if __name__ == "__main__":
    main()
