#!/usr/bin/env python3
"""
CogitoLearn Service 4 — Track 2: End-to-End Session Pipeline
One deterministic, offline run that chains ALL six requested functions
in a single session record (no Gemini key, no network):

  1. Bloom question generation      -> PedagogyCoordinator.generate_assessment
                                       (MCQ bank across all 5 Bloom levels + essay)
  2. Answer grading                 -> process_mcq_response (MCQ)
                                       + evaluate_essay_v2 (deterministic essay)
  3. Mastery tracking per concept   -> BKT state in StudentStateStore
  4. Next-review scheduling         -> FSRS schedule inside process_*_response
                                       (state.next_review_due) + FSRS-5 forecast
  5. Error-cause diagnosis          -> distractor misconception_id recorded by
                                       coordinator + AdvancedErrorDiagnoser
                                       confidence-scored diagnoses
  6. Next-session plan              -> coordinator.plan_next_session
                                       (prerequisite graph + mastery + due list)

Output: session_result.json (full structured record) + console summary.
Usage:
    ~/workspace/cogitolearn_v2/.venv/bin/python session_pipeline.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
# Repo layout: this file lives in services/4_adaptive_pedagogy/track2/,
# so parents[3] is the repo root. Fallback: the local v2 clone (standalone run).
_CANDIDATES = [Path(__file__).resolve().parents[3],
               Path.home() / "workspace" / "cogitolearn_v2"]
_V2 = next((c for c in _CANDIDATES
            if (c / "services" / "4_adaptive_pedagogy" / "pedagogy_coordinator.py").exists()),
           _CANDIDATES[-1])
_SERVICE = _V2 / "services" / "4_adaptive_pedagogy"
for _p in (str(_SERVICE), str(_V2)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common.contracts import (  # noqa: E402
    ConceptType, EvidenceSpan, PKGConcept, PKGEdge, RelationType,
)
from pedagogy_coordinator import PedagogyCoordinator  # noqa: E402

STUDENT = "track2_student"
ESSAY_ANSWER = (
    "تقوم آلية الانتباه على حساب أوزان تركيز لكل عنصر في التسلسل، ولذلك تربط المعطيات بالاستنتاجات.\n\n"
    "أولاً، حلّل آلية العمل يوضح أنها تقلل التشوهات في المعالجة لأن النموذج يركز على العناصر ذات الصلة. "
    "ثانياً، قارن بين الانتباه والأساليب التقليدية يُظهر تفوقه في ربط العناصر البعيدة، بينما تفقد الأساليب القديمة السياق الطويل.\n\n"
    "أخيراً، قيّم النتائج يثبت أن الانتباه حسّن الدقة، وبالتالي أصبح أساس النماذج الحديثة في معالجة اللغات الطبيعية."
)


def build_pkg():
    concepts = [
        PKGConcept(concept_id="tok", course_id="nlp101", name_ar="التقطيع المعجمي",
                   name_en="Tokenization", concept_type=ConceptType.DEFINITION, base_difficulty=0.3),
        PKGConcept(concept_id="emb", course_id="nlp101", name_ar="التضمينات",
                   name_en="Embeddings", concept_type=ConceptType.DEFINITION, base_difficulty=0.5),
        PKGConcept(concept_id="attn", course_id="nlp101", name_ar="آلية الانتباه",
                   name_en="Attention", concept_type=ConceptType.ALGORITHM, base_difficulty=0.7),
    ]
    edges = [
        PKGEdge(edge_id="e1", src_concept_id="tok", dst_concept_id="emb",
                relation_type=RelationType.PREREQUISITE_OF,
                provenance_span_ids=["span_1"], entailment_conf=0.95),
        PKGEdge(edge_id="e2", src_concept_id="emb", dst_concept_id="attn",
                relation_type=RelationType.PREREQUISITE_OF,
                provenance_span_ids=["span_2"], entailment_conf=0.93),
    ]
    spans = [
        EvidenceSpan(span_id="span_1", lecture_id="lec1",
                     content_text="Tokenization splits text into tokens; embeddings map tokens to vectors."),
        EvidenceSpan(span_id="span_2", lecture_id="lec2",
                     content_text="Attention computes focus weights over embedding vectors in a sequence."),
    ]
    return concepts, edges, spans


def run_session() -> dict:
    concepts, edges, spans = build_pkg()
    by_id = {c.concept_id: c for c in concepts}
    coord = PedagogyCoordinator()  # no API key -> deterministic rule-based paths

    record: dict = {"student_id": STUDENT, "functions": {}}

    # ---- 1) Bloom generation + 2) grading + 3) mastery + 4) FSRS + 5) diagnosis
    bloom_counts, feedbacks = {}, []
    for cid in ("tok", "emb"):
        pkg = coord.generate_assessment(by_id[cid], spans, include_essay=False,
                                        questions_per_bloom_level=1)
        for level, questions in pkg.mcqs_by_bloom.items():
            bloom_counts[level] = bloom_counts.get(level, 0) + len(questions)
            for i, q in enumerate(questions):
                correct = next(o for o in q.options if o.is_correct)
                # Deterministic script: the FIRST question of each concept is
                # answered with a misconception-mapped distractor (to exercise
                # diagnosis); all others are answered correctly.
                if i == 0 and cid == "tok":
                    chosen = next((o for o in q.options
                                   if not o.is_correct and o.misconception_id), correct)
                else:
                    chosen = correct
                fb = coord.process_mcq_response(STUDENT, q, chosen.option_id)
                feedbacks.append({
                    "concept_id": fb.concept_id, "item_id": fb.item_id,
                    "bloom_level": q.bloom_level.value, "is_correct": fb.is_correct,
                    "misconception_id": fb.misconception_id,
                    "mastery_before": round(fb.previous_mastery, 4),
                    "mastery_after": round(fb.updated_mastery, 4),
                    "next_review_due": fb.next_review_due,
                })
    record["functions"]["1_bloom_generation"] = {
        "levels_covered": sorted(bloom_counts), "questions_per_level": bloom_counts,
        "total_mcqs": sum(bloom_counts.values())}
    record["functions"]["2_grading_mcq"] = {
        "graded": len(feedbacks), "correct": sum(f["is_correct"] for f in feedbacks),
        "feedbacks": feedbacks}

    # ---- 2b) Essay grading (deterministic v2, no Gemini)
    essay_q = coord.essay_eval.generate_essay_question(by_id["attn"], spans)
    essay = coord.evaluate_essay_v2(essay_q, ESSAY_ANSWER)
    record["functions"]["2_grading_essay_v2"] = {
        "score": essay.total_score, "max_score": essay.max_score,
        "percentage": essay.score_percentage, "feedback": essay.feedback_text}

    # ---- 3) Mastery per concept + 4) next review per concept
    mastery = {}
    for cid in ("tok", "emb", "attn"):
        st = coord.get_student_mastery(STUDENT, cid)
        mastery[cid] = {"bkt_p_mastery": round(st.bkt_p_mastery, 4),
                        "level": coord.bkt.classify_mastery(st.bkt_p_mastery),
                        "next_review_due": st.next_review_due,
                        "diagnosed_misconceptions": list(st.diagnosed_misconceptions)}
    record["functions"]["3_mastery_per_concept"] = mastery
    record["functions"]["4_next_review_scheduling"] = {
        cid: m["next_review_due"] for cid, m in mastery.items()}

    # ---- 5) Error-cause diagnosis (confidence-scored)
    diagnoses = coord.diagnoser.diagnose_student(STUDENT)
    record["functions"]["5_error_diagnosis"] = [
        {"misconception_id": d.misconception_id, "concept_id": d.concept_id,
         "confidence": round(d.confidence, 3), "is_persistent": d.is_persistent,
         "remediation_ar": d.remediation_action_ar} for d in diagnoses]

    # ---- 6) Next-session plan + unified report
    plan = coord.plan_next_session(STUDENT, concepts, edges)
    record["functions"]["6_next_session_plan"] = {
        "total_minutes": plan.total_minutes if hasattr(plan, "total_minutes") else None,
        "steps": [{"order": s.order, "type": s.step_type, "concept_id": s.concept_id,
                   "minutes": s.estimated_minutes, "reason_ar": s.reason_ar}
                  for s in plan.steps]}
    report = coord.get_unified_student_report(
        STUDENT, pkg_concepts=concepts, pkg_edges=edges)
    record["unified_report"] = {
        "concepts_tracked": report.total_concepts_tracked,
        "average_mastery": round(report.average_mastery, 4),
        "due_now": report.due_review_count,
        "forecast_7_days": report.forecast_reviews_next_7_days,
        "persistent_misconceptions": report.persistent_misconception_count,
        "recommendations_ar": report.recommendations_ar}
    return record


def main() -> int:
    record = run_session()
    out = _HERE / "session_result.json"
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    f = record["functions"]
    print("Service 4 Track-2 session pipeline — OK")
    print(f" 1 Bloom levels : {f['1_bloom_generation']['levels_covered']} "
          f"({f['1_bloom_generation']['total_mcqs']} MCQs)")
    print(f" 2 MCQ grading  : {f['2_grading_mcq']['correct']}/{f['2_grading_mcq']['graded']} correct; "
          f"essay {f['2_grading_essay_v2']['percentage']}%")
    print(f" 3 Mastery      : " + ", ".join(
        f"{c}={m['bkt_p_mastery']}" for c, m in f["3_mastery_per_concept"].items()))
    print(f" 4 Next reviews : {f['4_next_review_scheduling']}")
    print(f" 5 Diagnoses    : {[(d['misconception_id'], d['confidence']) for d in f['5_error_diagnosis']]}")
    print(f" 6 Next session : {len(f['6_next_session_plan']['steps'])} steps")
    print(f" Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
