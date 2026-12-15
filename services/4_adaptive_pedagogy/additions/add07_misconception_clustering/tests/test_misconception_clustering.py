"""Tests for add07 misconception clustering (pure-Python cosine)."""

import math

import pytest
from misconception_clustering import (
    WrongAnswer,
    cluster_wrong_answers,
    cosine_similarity,
    evaluate_clustering,
    normalize_text,
    pattern_prototypes_from_library,
    similarity_matrix,
    suggest_patterns,
    tfidf_vectors,
    tokenize,
)

ANSWERS = [
    # Misconception 1: memorising training data / no generalisation.
    WrongAnswer(
        "a1",
        "النموذج يحفظ بيانات التدريب ولا يعمم على بيانات جديدة",
        student_id="s1",
        pattern_id="MISC_OVERGENERALIZATION",
    ),
    WrongAnswer(
        "a2",
        "النموذج يحفظ بيانات التدريب حفظا كاملا ولا يعمم ابدا",
        student_id="s2",
        pattern_id="MISC_OVERGENERALIZATION",
    ),
    WrongAnswer(
        "a3",
        "حفظ بيانات التدريب يمنع النموذج من التعميم على بيانات جديدة",
        student_id="s3",
    ),
    # Misconception 2: more layers = faster.
    WrongAnswer("b1", "زيادة عدد الطبقات تجعل النموذج اسرع دائما", student_id="s4"),
    WrongAnswer(
        "b2", "كلما زاد عدد الطبقات اصبح النموذج اسرع في التدريب", student_id="s5"
    ),
    # Misconception 3: high accuracy = great model, imbalance ignored.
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
    # Lone unrelated wrong answer.
    WrongAnswer("d1", "التعلم العميق يحتاج بطاقة رسومية قوية فقط", student_id="s8"),
]


# --- normalisation / tokenisation ------------------------------------------


def test_normalize_arabic_variants_and_diacritics():
    assert normalize_text("الإجابةُ الصَّحيحة") == "الاجابه الصحيحه"
    assert normalize_text("موسىٰ") == "موسي"
    assert normalize_text("Hello, WORLD!") == "hello world"


def test_tokenize_removes_stopwords_but_keeps_negation():
    tokens = tokenize("النموذج لا يعمم على البيانات")
    assert "لا" in tokens  # negation is diagnostic — kept
    assert "علي" not in tokens  # على (normalised) removed
    assert "النموذج" in tokens


# --- cosine -----------------------------------------------------------------


def test_cosine_sparse_and_dense():
    assert cosine_similarity({"x": 1.0}, {"x": 1.0}) == pytest.approx(1.0)
    assert cosine_similarity({"x": 1.0}, {"y": 1.0}) == 0.0
    assert cosine_similarity({}, {"x": 1.0}) == 0.0
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert cosine_similarity([1.0, 1.0], [1.0, 1.0]) == pytest.approx(1.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_cosine_rejects_mixed_and_mismatched_vectors():
    with pytest.raises(TypeError):
        cosine_similarity({"x": 1.0}, [1.0])
    with pytest.raises(ValueError):
        cosine_similarity([1.0, 2.0], [1.0])


def test_tfidf_vectors_are_unit_norm():
    vectors = tfidf_vectors([a.text for a in ANSWERS])
    for vec in vectors:
        assert math.sqrt(sum(w * w for w in vec.values())) == pytest.approx(1.0)
    assert tfidf_vectors([]) == []
    assert tfidf_vectors(["في من على"]) == [{}]  # stopword-only -> zero vector


def test_similarity_matrix_symmetric():
    matrix = similarity_matrix(tfidf_vectors([a.text for a in ANSWERS]))
    n = len(ANSWERS)
    for i in range(n):
        assert matrix[i][i] == pytest.approx(1.0)
        for j in range(n):
            assert matrix[i][j] == pytest.approx(matrix[j][i])


# --- clustering -------------------------------------------------------------


def test_clusters_group_same_misconception():
    result = cluster_wrong_answers(ANSWERS, threshold=0.20)
    groups = {frozenset(c.member_ids) for c in result.clusters}
    assert frozenset({"a1", "a2", "a3"}) in groups
    assert frozenset({"b1", "b2"}) in groups
    assert frozenset({"c1", "c2"}) in groups
    assert frozenset({"d1"}) in groups
    assert result.vector_source == "tfidf"
    assert result.n_answers == len(ANSWERS)


def test_cluster_metadata():
    result = cluster_wrong_answers(ANSWERS, threshold=0.20)
    biggest = result.clusters[0]  # largest first
    assert biggest.cluster_id == "C1"
    assert biggest.size == 3
    assert biggest.representative_id in biggest.member_ids
    assert 0.0 < biggest.cohesion <= 1.0
    assert biggest.top_terms  # label terms present
    assert biggest.majority_pattern_id == "MISC_OVERGENERALIZATION"
    assert biggest.student_ids == ("s1", "s2", "s3")
    assert result.cluster_of("d1").is_singleton
    assert result.cluster_of("missing") is None
    payload = result.to_dict()
    assert payload["n_clusters"] == len(result.clusters)
    assert payload["clusters"][0]["member_ids"] == ["a1", "a2", "a3"]


def test_higher_threshold_splits_more():
    loose = cluster_wrong_answers(ANSWERS, threshold=0.10)
    strict = cluster_wrong_answers(ANSWERS, threshold=0.90)
    assert len(strict.clusters) > len(loose.clusters)
    assert len(strict.clusters) == len(ANSWERS)  # nothing merges at 0.90


def test_clustering_is_deterministic():
    first = cluster_wrong_answers(ANSWERS, threshold=0.20).to_dict()
    second = cluster_wrong_answers(list(reversed(ANSWERS)), threshold=0.20).to_dict()
    assert {tuple(c["member_ids"]) for c in first["clusters"]} == {
        tuple(c["member_ids"]) for c in second["clusters"]
    }


def test_empty_and_single_answer():
    empty = cluster_wrong_answers([])
    assert empty.clusters == () and empty.n_answers == 0
    single = cluster_wrong_answers([ANSWERS[0]])
    assert len(single.clusters) == 1
    assert single.clusters[0].cohesion == 1.0


def test_identical_answers_cluster_together():
    answers = [
        WrongAnswer("x1", "النموذج يحفظ البيانات"),
        WrongAnswer("x2", "النموذج يحفظ البيانات"),
    ]
    result = cluster_wrong_answers(answers, threshold=0.99)
    assert len(result.clusters) == 1
    assert result.clusters[0].cohesion == pytest.approx(1.0)


def test_validation_errors():
    with pytest.raises(ValueError):
        cluster_wrong_answers(ANSWERS, threshold=1.5)
    with pytest.raises(ValueError):  # duplicate ids
        cluster_wrong_answers([ANSWERS[0], ANSWERS[0]])
    with pytest.raises(ValueError):  # empty text, no embedding
        cluster_wrong_answers([WrongAnswer("e1", "   ")])


# --- embedding mode ---------------------------------------------------------


def test_embedding_mode():
    answers = [
        WrongAnswer("e1", "نص أول", embedding=(1.0, 0.0, 0.0)),
        WrongAnswer("e2", "نص ثان مختلف تماما", embedding=(0.98, 0.20, 0.0)),
        WrongAnswer("e3", "نص ثالث", embedding=(0.0, 0.0, 1.0)),
    ]
    result = cluster_wrong_answers(answers, threshold=0.80)
    assert result.vector_source == "embedding"
    groups = {frozenset(c.member_ids) for c in result.clusters}
    assert groups == {frozenset({"e1", "e2"}), frozenset({"e3"})}


def test_embedding_validation():
    with pytest.raises(ValueError):  # mixed presence
        cluster_wrong_answers(
            [
                WrongAnswer("e1", "نص", embedding=(1.0, 0.0)),
                WrongAnswer("e2", "نص آخر"),
            ]
        )
    with pytest.raises(ValueError):  # dimension mismatch
        cluster_wrong_answers(
            [
                WrongAnswer("e1", "نص", embedding=(1.0, 0.0)),
                WrongAnswer("e2", "نص آخر", embedding=(1.0, 0.0, 0.0)),
            ]
        )


# --- pattern suggestion (pattern_library join) ------------------------------


class _FakePattern:
    """Duck-typed stand-in for MisconceptionPattern."""

    def __init__(self, name_ar, description_ar):
        self.name_ar = name_ar
        self.description_ar = description_ar


def test_pattern_prototypes_from_library_duck_typing():
    library = {
        "MISC_A": _FakePattern("حفظ البيانات", "يحفظ النموذج بيانات التدريب"),
        "MISC_B": "نص نموذجي مباشر",
    }
    prototypes = pattern_prototypes_from_library(library)
    assert prototypes["MISC_A"] == "حفظ البيانات يحفظ النموذج بيانات التدريب"
    assert prototypes["MISC_B"] == "نص نموذجي مباشر"


def test_suggest_patterns_matches_and_abstains():
    result = cluster_wrong_answers(ANSWERS, threshold=0.20)
    prototypes = {
        "MEMORISATION": "يحفظ النموذج بيانات التدريب ولا يعمم على بيانات جديدة",
        "LAYERS_SPEED": "زيادة عدد الطبقات تجعل النموذج اسرع",
        "ACCURACY_IMBALANCE": "الدقة العالية مع بيانات غير متوازنة لا تعني نموذجا ممتازا",
    }
    suggestions = {
        s.cluster_id: s
        for s in suggest_patterns(result, ANSWERS, prototypes, min_score=0.10)
    }
    by_members = {c.member_ids: suggestions[c.cluster_id] for c in result.clusters}
    assert by_members[("a1", "a2", "a3")].pattern_id == "MEMORISATION"
    assert by_members[("b1", "b2")].pattern_id == "LAYERS_SPEED"
    assert by_members[("c1", "c2")].pattern_id == "ACCURACY_IMBALANCE"
    # The lone GPU answer matches no prototype well enough -> candidate
    # new pattern, signalled by pattern_id=None.
    assert by_members[("d1",)].pattern_id is None
    for suggestion in suggestions.values():
        assert suggestion.score >= suggestion.runner_up_score


def test_suggest_patterns_requires_prototypes():
    result = cluster_wrong_answers(ANSWERS, threshold=0.20)
    with pytest.raises(ValueError):
        suggest_patterns(result, ANSWERS, {})


# --- evaluation -------------------------------------------------------------


def test_evaluate_clustering_perfect_and_imperfect():
    result = cluster_wrong_answers(ANSWERS, threshold=0.20)
    gold = {
        "a1": "mem",
        "a2": "mem",
        "a3": "mem",
        "b1": "layers",
        "b2": "layers",
        "c1": "acc",
        "c2": "acc",
        "d1": "gpu",
    }
    scores = evaluate_clustering(result, gold)
    assert scores["pairwise_f1"] == pytest.approx(1.0)
    assert scores["n_scored"] == 8

    wrong_gold = dict(gold, d1="mem")  # d1 should have joined a-cluster
    scores = evaluate_clustering(result, wrong_gold)
    assert scores["fn"] == 3
    assert scores["pairwise_recall"] < 1.0
