"""Tests for the Grounded MCQ Quality Gate.

The verifier is a deterministic stub with the exact signature of
Service 3's NLIVerifier.verify(question, answer, context) ->
{"grounded": bool, "score": 0-10, "unsupported_claims": [...]}.
No network, no LLM, no API key: these tests prove the GATE's logic
(accept / reject / fail-closed / regenerate), not the quality of any
real verifier -- that needs a labelled set and a live run (see README).
"""

import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcq_gate import MCQQualityGate, ReasonCode

EVIDENCE = {
    "span-1": "Gradient descent updates parameters in the direction "
    "opposite to the gradient of the loss.",
    "span-2": "The learning rate scales the size of each update step.",
}

CORRECT = "It moves parameters opposite to the loss gradient."
DISTRACTORS = [
    "It moves parameters along the loss gradient.",
    "It removes the need for a loss function.",
    "It guarantees a global minimum for any loss.",
]


class StubVerifier:
    """Maps answer text -> (grounded, score); records every call."""

    def __init__(self, table, default=(False, 1)):
        self.table = table
        self.default = default
        self.calls = []

    def verify(self, question, answer, context):
        self.calls.append((question, answer, context))
        grounded, score = self.table.get(answer, self.default)
        return {
            "grounded": grounded,
            "score": score,
            "unsupported_claims": [] if grounded else [answer],
        }


def make_question(
    correct=CORRECT,
    distractors=DISTRACTORS,
    span_ids=("span-1",),
    stem="What does gradient descent do?",
):
    options = [SimpleNamespace(option_id="opt_a", text=correct, is_correct=True)]
    options += [
        SimpleNamespace(option_id=f"opt_{chr(98 + i)}", text=t, is_correct=False)
        for i, t in enumerate(distractors)
    ]
    return SimpleNamespace(
        item_id="item-1",
        concept_id="c1",
        stem=stem,
        options=options,
        grounding_span_ids=list(span_ids),
    )


def gate_with(table, **kw):
    verifier = StubVerifier(table)
    return MCQQualityGate(verifier, **kw), verifier


# ---------------------------------------------------------------- accept
def test_accepts_entailed_answer_with_unsupported_distractors():
    gate, verifier = gate_with({CORRECT: (True, 9)})
    verdict = gate.check(make_question(), EVIDENCE)
    assert verdict.accepted, verdict.to_dict()
    assert verdict.reasons == []
    assert len(verdict.option_checks) == 4
    assert len(verifier.calls) == 4  # correct + 3 distractors


def test_verifier_sees_only_cited_spans():
    gate, verifier = gate_with({CORRECT: (True, 9)})
    gate.check(make_question(span_ids=("span-1",)), EVIDENCE)
    contexts = {c[2] for c in verifier.calls}
    assert len(contexts) == 1
    context = contexts.pop()
    assert "opposite to the gradient" in context
    assert "learning rate" not in context  # span-2 was not cited


def test_accepts_plain_dict_question_and_span_objects():
    gate, _ = gate_with({CORRECT: (True, 8)})
    question = {
        "item_id": "item-2",
        "stem": "What does gradient descent do?",
        "options": [
            {"option_id": "a", "text": CORRECT, "is_correct": True},
            {"option_id": "b", "text": DISTRACTORS[0], "is_correct": False},
        ],
        "grounding_span_ids": ["span-1"],
    }
    spans = [SimpleNamespace(span_id="span-1", content_text=EVIDENCE["span-1"])]
    assert gate.check(question, spans).accepted


# ---------------------------------------------------------------- reject
def test_rejects_answer_not_entailed_by_evidence():
    gate, _ = gate_with({})  # nothing is grounded
    verdict = gate.check(make_question(), EVIDENCE)
    assert not verdict.accepted
    assert verdict.reason_codes == [ReasonCode.ANSWER_NOT_ENTAILED.value]
    assert verdict.reasons[0].option_id == "opt_a"


def test_rejects_answer_grounded_but_below_score_threshold():
    gate, _ = gate_with({CORRECT: (True, 5)})  # default threshold is 7
    verdict = gate.check(make_question(), EVIDENCE)
    assert not verdict.accepted
    assert ReasonCode.ANSWER_NOT_ENTAILED.value in verdict.reason_codes


def test_rejects_distractor_that_is_also_correct():
    gate, _ = gate_with({CORRECT: (True, 9), DISTRACTORS[1]: (True, 8)})
    verdict = gate.check(make_question(), EVIDENCE)
    assert not verdict.accepted
    assert verdict.reason_codes == [ReasonCode.DISTRACTOR_ALSO_CORRECT.value]
    assert verdict.reasons[0].option_id == "opt_c"


def test_rejects_unknown_grounding_span_without_calling_verifier():
    gate, verifier = gate_with({CORRECT: (True, 9)})
    verdict = gate.check(make_question(span_ids=("span-404",)), EVIDENCE)
    assert not verdict.accepted
    assert ReasonCode.UNKNOWN_GROUNDING_SPAN.value in verdict.reason_codes
    assert verifier.calls == []


def test_rejects_question_with_no_grounding_spans():
    gate, verifier = gate_with({CORRECT: (True, 9)})
    verdict = gate.check(make_question(span_ids=()), EVIDENCE)
    assert not verdict.accepted
    assert ReasonCode.NO_GROUNDING_SPANS.value in verdict.reason_codes
    assert verifier.calls == []


def test_rejects_two_correct_options():
    gate, _ = gate_with({CORRECT: (True, 9)})
    q = make_question()
    q.options[1].is_correct = True
    verdict = gate.check(q, EVIDENCE)
    assert not verdict.accepted
    assert ReasonCode.NOT_EXACTLY_ONE_CORRECT.value in verdict.reason_codes


def test_rejects_duplicate_option_text():
    gate, _ = gate_with({CORRECT: (True, 9)})
    q = make_question(distractors=[CORRECT, DISTRACTORS[0], DISTRACTORS[1]])
    verdict = gate.check(q, EVIDENCE)
    assert not verdict.accepted
    assert ReasonCode.DUPLICATE_OPTION.value in verdict.reason_codes


def test_verifier_exception_fails_closed():
    class ExplodingVerifier:
        def verify(self, question, answer, context):
            raise RuntimeError("LLM unavailable")

    gate = MCQQualityGate(ExplodingVerifier())
    verdict = gate.check(make_question(), EVIDENCE)
    assert not verdict.accepted
    assert set(verdict.reason_codes) == {ReasonCode.VERIFIER_ERROR.value}


def test_malformed_verifier_reply_fails_closed():
    class GarbageVerifier:
        def verify(self, question, answer, context):
            return "yes probably"

    gate = MCQQualityGate(GarbageVerifier())
    verdict = gate.check(make_question(), EVIDENCE)
    assert not verdict.accepted
    assert ReasonCode.VERIFIER_ERROR.value in verdict.reason_codes


# ------------------------------------------------------- filter / regenerate
def test_filter_partitions_and_counts_rejections_by_reason():
    gate, _ = gate_with({CORRECT: (True, 9), DISTRACTORS[0]: (True, 9)})
    good = make_question(distractors=DISTRACTORS[1:])  # accepted
    bad = make_question()  # distractor ok'd
    ungrounded = make_question(span_ids=())  # no spans
    accepted, rejected, summary = gate.filter([good, bad, ungrounded], EVIDENCE)
    assert accepted == [good]
    assert [q for q, _ in rejected] == [bad, ungrounded]
    assert summary["generated"] == 3
    assert summary["accepted"] == 1 and summary["rejected"] == 2
    assert summary["rejections_by_reason"] == {
        "DISTRACTOR_ALSO_CORRECT": 1,
        "NO_GROUNDING_SPANS": 1,
    }


def test_generate_gated_regenerates_after_rejection():
    gate, _ = gate_with({CORRECT: (True, 9)})
    seen_feedback = []

    def generate(attempt, last_reason_codes):
        seen_feedback.append(list(last_reason_codes))
        if attempt == 1:
            return [make_question(span_ids=())]  # rejected: ungrounded
        return [make_question()]  # accepted

    accepted, rejections = gate.generate_gated(generate, EVIDENCE, max_attempts=3)
    assert len(accepted) == 1
    assert len(rejections) == 1
    assert seen_feedback[0] == []
    assert seen_feedback[1] == ["NO_GROUNDING_SPANS"]  # fed back to generator


def test_generate_gated_abstains_when_attempts_exhausted():
    gate, _ = gate_with({})  # answer never entailed
    accepted, rejections = gate.generate_gated(
        lambda attempt, codes: [make_question()], EVIDENCE, max_attempts=2
    )
    assert accepted == []  # caller must abstain, not serve rejected
    assert len(rejections) == 2
