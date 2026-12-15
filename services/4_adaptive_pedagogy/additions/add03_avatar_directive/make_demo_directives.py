"""Generate one hologram payload per bridge path -> demo_directives.json.

Run:  PYTHONPATH=$HOME/.local/lib/python3.12/site-packages python3 make_demo_directives.py
Proves end-to-end: Service4 MCQ (correct/mastered/wrong+misconception/
wrong-no-evidence), Service3 verified (explain/abstain), FSRS due reviews.
Generic tutor persona only; no real person's image or voice.
"""

import json

from avatar_directive import (
    from_due_reviews,
    from_mcq_feedback,
    from_verified_response,
    to_hologram_payload,
)

Q = {"grounding_span_ids": ["span-1", "span-2"]}
cases = {
    "celebrate": from_mcq_feedback(
        {
            "is_correct": True,
            "student_id": "s1",
            "concept_id": "attention",
            "previous_mastery": 0.80,
            "updated_mastery": 0.91,
            "feedback_message": "إجابة صحيحة، أتقنت فكرة الانتباه.",
        },
        Q,
    ),
    "correct_misconception": from_mcq_feedback(
        {
            "is_correct": False,
            "student_id": "s1",
            "concept_id": "attention",
            "previous_mastery": 0.40,
            "updated_mastery": 0.35,
            "feedback_message": "ليست الإجابة الصحيحة، دعنا نراجع الدليل معًا.",
            "misconception_id": "MISC_TOKENIZATION_CONFUSION",
            "misconception_explanation": "الانتباه لا يقلل حجم المفردات، بل يربط الكلمات ببعضها.",
        },
        Q,
    ),
    "wrong_no_evidence": from_mcq_feedback(
        {
            "is_correct": False,
            "student_id": "s1",
            "concept_id": "attention",
            "previous_mastery": 0.40,
            "updated_mastery": 0.38,
            "feedback_message": "حاول مرة أخرى، ركّز على كلمات السؤال.",
        },
        None,
    ),
    "explain": from_verified_response(
        {
            "status": "VERIFIED",
            "verified_answer": "الانتباه الذاتي يربط كل كلمة ببقية الكلمات في الجملة.",
            "claims": [
                {"is_entailed": True, "cited_span_ids": ["span-7"]},
                {"is_entailed": False, "cited_span_ids": ["span-99"]},
            ],
        }
    ),
    "abstain": from_verified_response(
        {"status": "ABSTAINED", "verified_answer": "", "claims": []}
    ),
    "due_reviews": from_due_reviews("s1", [object(), object(), object()]),
}
out = {k: to_hologram_payload(v) for k, v in cases.items()}
with open("demo_directives.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
for k, p in out.items():
    print(
        k,
        "->",
        p["intent"],
        "|",
        p["emotion"],
        "|",
        p["gesture"],
        "| cue:",
        p["visual"]["kind"],
        "| grounding:",
        p["grounding_span_ids"],
    )
assert out["abstain"]["grounding_span_ids"] == []
assert "span-99" not in out["explain"]["grounding_span_ids"]  # unentailed dropped
print("OK: 6 payloads written to demo_directives.json")
