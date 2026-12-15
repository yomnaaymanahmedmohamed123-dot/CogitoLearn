"""Grounded MCQ Quality Gate for CogitoLearn (addition add02).

Sits between Service 4's ``bloom_engine/mcq_generator.py``
(``MCQGenerator.generate_mcq`` / ``generate_bloom_bank``, which return
``common.contracts.MCQQuestion`` objects carrying ``grounding_span_ids``)
and the student: every generated question must pass this gate before it
is served, otherwise it is rejected (and may be regenerated).

A question is ACCEPTED only if all of the following hold:

1. Structure: non-empty stem, at least two options, exactly one option
   with ``is_correct=True``, and no two options with the same text
   (after whitespace/case normalisation).
2. Grounding references: ``grounding_span_ids`` is non-empty and every
   cited id resolves to a supplied evidence span with non-empty text.
   The verifier only ever sees the cited spans, never the whole lecture.
3. Answer entailment: Service 3's verifier judges the correct option
   to be supported by the cited evidence
   (``grounded=True`` and ``score >= threshold`` on its 0-10 scale).
4. Distractor falsity: no distractor is judged supported by the cited
   evidence under the same criterion -- a supported distractor means
   the item has more than one defensible answer.

The gate FAILS CLOSED: a verifier exception or a malformed verifier
reply rejects the question instead of letting it through unverified.

Verifier interface: any object with
``verify(question: str, answer: str, context: str) -> dict`` returning
``{"grounded": bool, "score": <0-10>, "unsupported_claims": [...]}``.
That is exactly the signature of Service 3's
``verifiers/nli_verifier.py: NLIVerifier.verify``, so an ``NLIVerifier``
instance can be passed in directly. (In the current codebase that
verifier is an LLM-prompt fact-checker, not a local mDeBERTa model;
this module does not change that, it only consumes its verdict.)

Questions, options and evidence spans are duck-typed: Pydantic contract
objects (``MCQQuestion`` / ``MCQOption`` / ``EvidenceSpan``), plain
objects with the same attributes, or plain dicts with the same keys
(e.g. ``question.model_dump()``) are all accepted. No third-party
dependency is required by this module itself.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    Any,
)


class ReasonCode(str, Enum):
    """Machine-readable rejection reasons for a gated MCQ item."""

    EMPTY_STEM = "EMPTY_STEM"
    TOO_FEW_OPTIONS = "TOO_FEW_OPTIONS"
    EMPTY_OPTION = "EMPTY_OPTION"
    NOT_EXACTLY_ONE_CORRECT = "NOT_EXACTLY_ONE_CORRECT"
    DUPLICATE_OPTION = "DUPLICATE_OPTION"
    NO_GROUNDING_SPANS = "NO_GROUNDING_SPANS"
    UNKNOWN_GROUNDING_SPAN = "UNKNOWN_GROUNDING_SPAN"
    EMPTY_EVIDENCE = "EMPTY_EVIDENCE"
    ANSWER_NOT_ENTAILED = "ANSWER_NOT_ENTAILED"
    DISTRACTOR_ALSO_CORRECT = "DISTRACTOR_ALSO_CORRECT"
    VERIFIER_ERROR = "VERIFIER_ERROR"


@dataclass
class GateReason:
    """One rejection reason: code, human detail, offending option if any."""

    code: ReasonCode
    detail: str
    option_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable dict form."""
        return {
            "code": self.code.value,
            "detail": self.detail,
            "option_id": self.option_id,
        }


@dataclass
class OptionCheck:
    """One verifier call: how one option fared against the evidence."""

    option_id: str
    is_correct: bool
    grounded: bool
    score: float | None
    unsupported_claims: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable dict form."""
        return {
            "option_id": self.option_id,
            "is_correct": self.is_correct,
            "grounded": self.grounded,
            "score": self.score,
            "unsupported_claims": list(self.unsupported_claims),
        }


@dataclass
class GateVerdict:
    """Gate outcome for one item: accepted flag plus every reason found."""

    item_id: str | None
    accepted: bool
    reasons: list[GateReason] = field(default_factory=list)
    option_checks: list[OptionCheck] = field(default_factory=list)
    grounding_span_ids: list[str] = field(default_factory=list)

    @property
    def reason_codes(self) -> list[str]:
        """Reason codes as plain strings, in the order they were found."""
        return [r.code.value for r in self.reasons]

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable dict form."""
        return {
            "item_id": self.item_id,
            "accepted": self.accepted,
            "reasons": [r.to_dict() for r in self.reasons],
            "option_checks": [c.to_dict() for c in self.option_checks],
            "grounding_span_ids": list(self.grounding_span_ids),
        }


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().casefold()


def _evidence_index(evidence: Any) -> dict[str, str]:
    """Normalise evidence into {span_id: text}.

    Accepts a mapping id -> text/span, or an iterable of EvidenceSpan-like
    objects/dicts with ``span_id`` and ``content_text``.
    """
    index: dict[str, str] = {}
    if evidence is None:
        return index
    if isinstance(evidence, Mapping):
        items = evidence.items()
        for span_id, value in items:
            text = value if isinstance(value, str) else _get(value, "content_text", "")
            index[str(span_id)] = text or ""
        return index
    for span in evidence:
        span_id = _get(span, "span_id")
        if span_id is not None:
            index[str(span_id)] = _get(span, "content_text", "") or ""
    return index


class MCQQualityGate:
    """Reject generated MCQs whose answer is not entailed by the cited
    evidence, or that have a distractor which is also supported by it.

    ``threshold`` is on the verifier's 0-10 score scale; the default 7.0
    matches ``NLIVerifier``'s own default threshold in Service 3.
    """

    def __init__(self, verifier: Any, threshold: float = 7.0):
        if not hasattr(verifier, "verify"):
            raise TypeError("verifier must provide verify(question, answer, context)")
        self.verifier = verifier
        self.threshold = float(threshold)

    # -- internal -----------------------------------------------------
    def _entailed(self, check: OptionCheck) -> bool:
        if not check.grounded:
            return False
        return check.score is None or check.score >= self.threshold

    def _verify_option(
        self, stem: str, option: Any, context: str, verdict: GateVerdict
    ) -> OptionCheck | None:
        option_id = str(_get(option, "option_id", "") or "")
        try:
            out = self.verifier.verify(stem, _get(option, "text", "") or "", context)
        except Exception as exc:  # noqa: BLE001 -- fail closed, never serve unverified
            verdict.reasons.append(
                GateReason(
                    ReasonCode.VERIFIER_ERROR,
                    f"verifier raised {type(exc).__name__}: {exc}",
                    option_id or None,
                )
            )
            return None
        if not isinstance(out, Mapping) or "grounded" not in out:
            verdict.reasons.append(
                GateReason(
                    ReasonCode.VERIFIER_ERROR,
                    f"malformed verifier reply: {out!r}",
                    option_id or None,
                )
            )
            return None
        score = out.get("score")
        try:
            score = None if score is None else float(score)
        except (TypeError, ValueError):
            verdict.reasons.append(
                GateReason(
                    ReasonCode.VERIFIER_ERROR,
                    f"non-numeric verifier score: {score!r}",
                    option_id or None,
                )
            )
            return None
        check = OptionCheck(
            option_id=option_id,
            is_correct=bool(_get(option, "is_correct", False)),
            grounded=bool(out.get("grounded")),
            score=score,
            unsupported_claims=[str(c) for c in (out.get("unsupported_claims") or [])],
        )
        verdict.option_checks.append(check)
        return check

    # -- public -------------------------------------------------------
    def check(self, question: Any, evidence: Any) -> GateVerdict:
        """Gate one MCQQuestion-like object against its cited evidence."""
        verdict = GateVerdict(item_id=_get(question, "item_id"), accepted=False)
        stem = (_get(question, "stem", "") or "").strip()
        options = list(_get(question, "options", []) or [])
        span_ids = [str(s) for s in (_get(question, "grounding_span_ids", []) or [])]
        verdict.grounding_span_ids = span_ids

        if not stem:
            verdict.reasons.append(GateReason(ReasonCode.EMPTY_STEM, "stem is empty"))
        if len(options) < 2:
            verdict.reasons.append(
                GateReason(ReasonCode.TOO_FEW_OPTIONS, f"only {len(options)} option(s)")
            )
        seen: dict[str, str] = {}
        for opt in options:
            oid = str(_get(opt, "option_id", "") or "")
            text = _normalise(_get(opt, "text", "") or "")
            if not text:
                verdict.reasons.append(
                    GateReason(
                        ReasonCode.EMPTY_OPTION, "option text is empty", oid or None
                    )
                )
            elif text in seen:
                verdict.reasons.append(
                    GateReason(
                        ReasonCode.DUPLICATE_OPTION,
                        f"same text as option {seen[text]!r}",
                        oid or None,
                    )
                )
            else:
                seen[text] = oid
        correct = [o for o in options if _get(o, "is_correct", False)]
        if len(correct) != 1:
            verdict.reasons.append(
                GateReason(
                    ReasonCode.NOT_EXACTLY_ONE_CORRECT,
                    f"{len(correct)} option(s) marked correct, expected exactly 1",
                )
            )

        index = _evidence_index(evidence)
        if not span_ids:
            verdict.reasons.append(
                GateReason(
                    ReasonCode.NO_GROUNDING_SPANS,
                    "grounding_span_ids is empty; answer cannot be checked",
                )
            )
        unknown = [s for s in span_ids if s not in index]
        if unknown:
            verdict.reasons.append(
                GateReason(
                    ReasonCode.UNKNOWN_GROUNDING_SPAN,
                    f"cited span id(s) not in supplied evidence: {unknown}",
                )
            )
        cited_texts = [index[s].strip() for s in span_ids if s in index]
        if span_ids and not unknown and not any(cited_texts):
            verdict.reasons.append(
                GateReason(
                    ReasonCode.EMPTY_EVIDENCE, "all cited evidence spans are empty"
                )
            )

        if verdict.reasons:
            return verdict  # structural/reference failure: no verifier calls

        context = "\n".join(f"[{sid}]: {index[sid]}" for sid in span_ids)
        for opt in options:
            check = self._verify_option(stem, opt, context, verdict)
            if check is None:
                continue  # VERIFIER_ERROR already recorded
            if check.is_correct and not self._entailed(check):
                verdict.reasons.append(
                    GateReason(
                        ReasonCode.ANSWER_NOT_ENTAILED,
                        "correct option not supported by cited evidence "
                        f"(grounded={check.grounded}, score={check.score}, "
                        f"threshold={self.threshold}); unsupported: "
                        f"{check.unsupported_claims}",
                        check.option_id or None,
                    )
                )
            if not check.is_correct and self._entailed(check):
                verdict.reasons.append(
                    GateReason(
                        ReasonCode.DISTRACTOR_ALSO_CORRECT,
                        "distractor is also supported by cited evidence "
                        f"(grounded={check.grounded}, score={check.score}); "
                        "item has more than one defensible answer",
                        check.option_id or None,
                    )
                )

        verdict.accepted = not verdict.reasons
        return verdict

    def filter(
        self, questions: Sequence[Any], evidence: Any
    ) -> tuple[list[Any], list[tuple[Any, GateVerdict]], dict[str, Any]]:
        """Partition generated questions into (accepted, rejected, summary).

        ``summary`` carries the counts a paper can report (generated /
        accepted / rejected and rejections by reason code). The numbers
        are computed from the actual run, never assumed.
        """
        accepted: list[Any] = []
        rejected: list[tuple[Any, GateVerdict]] = []
        by_reason: dict[str, int] = {}
        for q in questions:
            verdict = self.check(q, evidence)
            if verdict.accepted:
                accepted.append(q)
            else:
                rejected.append((q, verdict))
                for code in verdict.reason_codes:
                    by_reason[code] = by_reason.get(code, 0) + 1
        total = len(questions)
        summary = {
            "generated": total,
            "accepted": len(accepted),
            "rejected": len(rejected),
            "acceptance_rate": (len(accepted) / total) if total else None,
            "rejections_by_reason": by_reason,
        }
        return accepted, rejected, summary

    def generate_gated(
        self,
        generate_fn: Callable[[int, list[str]], Iterable[Any]],
        evidence: Any,
        max_attempts: int = 3,
    ) -> tuple[list[Any], list[GateVerdict]]:
        """Generate -> gate -> regenerate-on-rejection loop.

        ``generate_fn(attempt, last_rejection_reason_codes)`` returns an
        iterable of candidate questions (e.g. a closure over
        ``MCQGenerator.generate_mcq(...)``). Returns the accepted
        questions from the first attempt that yields at least one, plus
        every rejection verdict seen along the way (for logging/metrics).
        If no attempt yields an accepted question, returns ``([], verdicts)``
        -- the caller must then abstain rather than serve a rejected item.
        """
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        all_rejections: list[GateVerdict] = []
        last_codes: list[str] = []
        for attempt in range(1, max_attempts + 1):
            candidates = list(generate_fn(attempt, last_codes))
            accepted, rejected, _ = self.filter(candidates, evidence)
            all_rejections.extend(v for _, v in rejected)
            if accepted:
                return accepted, all_rejections
            last_codes = [c for _, v in rejected for c in v.reason_codes]
        return [], all_rejections


__all__ = ["GateReason", "GateVerdict", "MCQQualityGate", "OptionCheck", "ReasonCode"]
