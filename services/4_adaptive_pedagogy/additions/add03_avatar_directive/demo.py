"""Demo: MCQ feedback -> AvatarDirective -> hologram payload (JSON)."""

import json

from avatar_directive import from_mcq_feedback, to_hologram_payload

feedback = {
    "student_id": "s1",
    "concept_id": "C_ATTENTION",
    "item_id": "q1",
    "is_correct": False,
    "selected_option_id": "o2",
    "correct_option_id": "o1",
    "misconception_id": "MISC_TOKENIZATION_CONFUSION",
    "misconception_explanation": "الانتباه لا يقلل حجم المفردات، بل يربط الكلمات ببعضها.",
    "previous_mastery": 0.40,
    "updated_mastery": 0.35,
    "feedback_message": "ليست الإجابة الصحيحة، دعنا نراجع الدليل معًا.",
}
question = {"grounding_span_ids": ["span-1", "span-2"]}

if __name__ == "__main__":
    directive = from_mcq_feedback(feedback, question)
    print(json.dumps(to_hologram_payload(directive), ensure_ascii=False, indent=2))
