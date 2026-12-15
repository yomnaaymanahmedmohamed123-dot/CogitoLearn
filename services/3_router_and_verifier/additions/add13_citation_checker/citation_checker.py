"""
Grounding Citation Checker — CogitoLearn addition 13
=====================================================
قاعدة واحدة صارمة: **كل ادعاء (claim) لازم يكون له span دليل صالح، وإلا رفض.**

"صالح" هنا مش مجرد إن الـ citation موجود شكليًا؛ الفحص على 4 طبقات:

1. **Structural** — الادعاء غير فارغ، وله citation واحد على الأقل، وكل
   span مُستشهَد به موجود فعلًا في سجل الأدلة المُسترجعة (مش id مخترَع)،
   ومحتواه غير فارغ، وينتمي لنفس المحاضرة إن حُدّدت.
2. **Span integrity** — لو الادعاء مرفق باقتباس حرفي (quote) أو إزاحات
   (char offsets)، لازم الاقتباس يكون جزءًا فعليًا من نص الـ span،
   والإزاحات تطابق النص عندها بالضبط.
3. **Support** — دعم معجمي حتمي (deterministic، بدون LLM):
   نسبة كلمات المحتوى في الادعاء الموجودة في الدليل ≥ عتبة،
   و**كل رقم في الادعاء لازم يظهر في الدليل** (الأرقام المخترعة هي
   أشهر هلوسة)، وعدم تعارض النفي بين الادعاء والدليل.
4. **Entailment (اختياري)** — دالة NLI قابلة للحقن
   ``entailment_fn(premise, hypothesis) -> float``؛ إن وُجدت لازم
   تتجاوز عتبتها. دي نقطة الربط مع ``NLIVerifier`` الحالي في Service 3.

الوحدة stdlib فقط (بدون pydantic/torch) عشان تشتغل في أي بيئة،
وتقبل مدخلات Service 3 كما هي: كائنات ``EvidenceSpan`` / ``AtomicClaim``
من ``common/contracts.py`` أو dicts بنفس أسماء الحقول — بدون استيراد الأصل.

الاستخدام الأساسي::

    checker = CitationChecker(spans)                 # spans من Service 2
    report = checker.check_claims(claims)            # claims من الـ LLM
    if not report.accepted:
        # ارفض / أعد التوليد بـ strict / امتنع (abstain)
        ...

أو من نص إجابة فيه citations مضمّنة مثل ``[span-42]``::

    report = checker.check_answer(answer_text)       # كل جملة = ادعاء
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

__all__ = [
    "CheckReport",
    "CheckerConfig",
    "CitationChecker",
    "Claim",
    "ClaimVerdict",
    "EvidenceSpan",
    "RejectReason",
    "content_tokens",
    "extract_numbers",
    "normalize_text",
]


# ---------------------------------------------------------------------------
# Data model (mirrors common/contracts.py field names, stdlib only)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvidenceSpan:
    """مرآة خفيفة لـ ``common.contracts.EvidenceSpan`` (نفس أسماء الحقول)."""

    span_id: str
    content_text: str
    lecture_id: str | None = None
    hierarchy_level: int = 0  # 0 micro-chunk, 1 section, 2 RAPTOR summary
    modality_kind: str = "PROSE"

    @classmethod
    def coerce(cls, obj: Any) -> EvidenceSpan:
        """Accept an instance, a dict, or a contract-like object; return this type."""
        if isinstance(obj, cls):
            return obj
        get = (
            (lambda k, d=None: obj.get(k, d))
            if isinstance(obj, dict)
            else (lambda k, d=None: getattr(obj, k, d))
        )
        return cls(
            span_id=str(get("span_id")),
            content_text=str(get("content_text") or ""),
            lecture_id=get("lecture_id"),
            hierarchy_level=int(get("hierarchy_level", 0) or 0),
            modality_kind=str(get("modality_kind", "PROSE") or "PROSE"),
        )


@dataclass(frozen=True)
class Claim:
    """مرآة خفيفة لـ ``common.contracts.AtomicClaim`` + اقتباس/إزاحات اختيارية."""

    statement: str
    cited_span_ids: tuple[str, ...] = ()
    claim_id: str | None = None
    quote: str | None = None  # اقتباس حرفي من الدليل
    quote_span_id: str | None = None  # الـ span صاحب الاقتباس
    char_start: int | None = None  # إزاحة بداية الاقتباس
    char_end: int | None = None  # إزاحة نهايته (exclusive)

    @classmethod
    def coerce(cls, obj: Any) -> Claim:
        """Accept an instance, a dict, or a contract-like object; return this type."""
        if isinstance(obj, cls):
            return obj
        if isinstance(obj, str):
            return cls(statement=obj)
        get = (
            (lambda k, d=None: obj.get(k, d))
            if isinstance(obj, dict)
            else (lambda k, d=None: getattr(obj, k, d))
        )
        cited = get("cited_span_ids") or get("citations") or ()
        return cls(
            statement=str(get("statement") or get("text") or ""),
            cited_span_ids=tuple(str(c) for c in cited),
            claim_id=get("claim_id"),
            quote=get("quote"),
            quote_span_id=get("quote_span_id"),
            char_start=get("char_start"),
            char_end=get("char_end"),
        )


class RejectReason(str, Enum):
    """Machine-readable reasons a claim can fail citation checking."""

    EMPTY_CLAIM = "empty_claim"
    NO_CITATION = "no_citation"  # ادعاء بلا أي citation
    UNKNOWN_SPAN = "unknown_span"  # id مخترَع / غير مُسترجع
    EMPTY_SPAN = "empty_span"  # span موجود لكن بلا محتوى
    WRONG_LECTURE = "wrong_lecture"  # دليل من محاضرة أخرى
    SUMMARY_ONLY = "summary_only"  # دليل ملخّص RAPTOR فقط (إن مُنع)
    QUOTE_NOT_IN_SPAN = "quote_not_in_span"  # اقتباس غير موجود حرفيًا
    OFFSET_MISMATCH = "offset_mismatch"  # إزاحات لا تطابق النص
    UNSUPPORTED = "unsupported"  # دعم معجمي دون العتبة
    NUMBER_NOT_IN_EVIDENCE = "number_not_in_evidence"
    NEGATION_MISMATCH = "negation_mismatch"
    NOT_ENTAILED = "not_entailed"  # فشل NLI المحقون
    DUPLICATE_SPAN_ID = "duplicate_span_id"  # سجل أدلة ملوّث


@dataclass
class ClaimVerdict:
    """Verdict for one claim: accepted, reasons, support/entailment scores."""

    claim: Claim
    accepted: bool
    reasons: list[RejectReason] = field(default_factory=list)
    support_score: float = 0.0  # نسبة كلمات المحتوى المدعومة [0,1]
    entailment_score: float | None = None
    valid_span_ids: list[str] = field(default_factory=list)
    detail: str = ""


@dataclass
class CheckReport:
    """Verdicts for all claims plus evidence-registry errors."""

    verdicts: list[ClaimVerdict]
    registry_errors: list[RejectReason] = field(default_factory=list)

    @property
    def accepted(self) -> bool:
        """القبول الكلي: كل ادعاء مقبول + سجل أدلة سليم + ادعاء واحد على الأقل."""
        return (
            bool(self.verdicts)
            and not self.registry_errors
            and all(v.accepted for v in self.verdicts)
        )

    @property
    def faithfulness_score(self) -> float:
        """متوافق مع ``VerifiedResponse.faithfulness_score`` في contracts."""
        if not self.verdicts:
            return 0.0
        return sum(v.accepted for v in self.verdicts) / len(self.verdicts)

    @property
    def rejected(self) -> list[ClaimVerdict]:
        """Claims that failed checking."""
        return [v for v in self.verdicts if not v.accepted]

    def status(self) -> str:
        """قيم ``VerifiedResponse.status``: VERIFIED / PARTIALLY_GROUNDED / ABSTAINED."""
        if self.accepted:
            return "VERIFIED"
        if any(v.accepted for v in self.verdicts):
            return "PARTIALLY_GROUNDED"
        return "ABSTAINED"

    def grounded_answer(self, separator: str = " ") -> str:
        """الإجابة بعد حذف كل ادعاء مرفوض (وضع partial بدل الرفض الكلي)."""
        return separator.join(
            v.claim.statement.strip() for v in self.verdicts if v.accepted
        )


@dataclass(frozen=True)
class CheckerConfig:
    """Thresholds and switches for citation checking."""

    min_support: float = 0.5  # عتبة الدعم المعجمي
    require_numbers_in_evidence: bool = True
    check_negation: bool = True
    allow_summary_spans: bool = True  # hierarchy_level == 2 (RAPTOR)
    expected_lecture_id: str | None = None
    entailment_threshold: float = 0.5
    # جُمل لا تُعد ادعاءات في check_answer (امتناع/تحية) — تُعفى من citation
    exempt_patterns: tuple[str, ...] = (
        r"المعلومة (دي )?مش موجودة",
        r"not (available|found) in the lecture",
        r"^\s*(مرحباً|أهلاً|hello|hi)\b",
    )


# ---------------------------------------------------------------------------
# Normalization (Arabic + English) — deterministic, no external deps
# ---------------------------------------------------------------------------

_AR_DIACRITICS = re.compile(r"[\u064b-\u0652\u0670\u0640]")  # تشكيل + تطويل
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_ALEF = str.maketrans(
    {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"}
)

_STOPWORDS = frozenset(
    [
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "with",
        "by",
        "and",
        "or",
        "but",
        "if",
        "then",
        "than",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "as",
        "from",
        "into",
        "about",
        "over",
        "under",
        "between",
        "each",
        "other",
        "more",
        "most",
        "such",
        "only",
        "also",
        "can",
        "will",
        "would",
        "should",
        "في",
        "من",
        "الي",
        "علي",
        "عن",
        "ان",
        "أن",
        "ما",
        "لا",
        "لم",
        "لن",
        "هو",
        "هي",
        "كان",
        "كانت",
        "يكون",
        "تكون",
        "هذا",
        "هذه",
        "ذلك",
        "تلك",
        "التي",
        "الذي",
        "مع",
        "عند",
        "لدى",
        "بين",
        "غير",
        "كل",
        "أي",
        "كما",
        "قد",
        "لقد",
        "يتم",
        "تم",
        "ذات",
        "نفس",
    ]
)

_NEGATIONS = frozenset(
    [
        "not",
        "no",
        "never",
        "none",
        "cannot",
        "can't",
        "doesn't",
        "don't",
        "isn't",
        "aren't",
        "لا",
        "لم",
        "لن",
        "ليس",
        "ليست",
        "غير",
        "دون",
    ]
)

_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u0621-\u064a]+")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


def normalize_text(text: str) -> str:
    """توحيد عربي/إنجليزي للمقارنة: تشكيل، همزات، أرقام عربية، حالة أحرف."""
    text = unicodedata.normalize("NFKC", text or "")
    text = _AR_DIACRITICS.sub("", text)
    text = text.translate(_AR_DIGITS).translate(_ALEF)
    return text.lower()


def content_tokens(text: str) -> list[str]:
    """كلمات المحتوى فقط (بدون stopwords وبدون أرقام — الأرقام تُفحص وحدها)."""
    return [
        t
        for t in _TOKEN_RE.findall(normalize_text(text))
        if t not in _STOPWORDS and not t.isdigit() and len(t) > 1
    ]


def extract_numbers(text: str) -> list[str]:
    """الأرقام بصيغة موحّدة: ٣٫٥٠ و 3.50 و 3.5 كلها «3.5»."""
    out = []
    for raw in _NUMBER_RE.findall(normalize_text(text).replace("٫", ".")):
        out.append(
            str(int(float(raw)))
            if float(raw).is_integer()
            else str(float(raw)).rstrip("0").rstrip(".")
        )
    return out


def _has_negation(text: str) -> bool:
    return any(t in _NEGATIONS for t in _TOKEN_RE.findall(normalize_text(text)))


# ---------------------------------------------------------------------------
# The checker
# ---------------------------------------------------------------------------


class CitationChecker:
    """
    بوابة تأريض (grounding gate) توضع في Service 3 بعد توليد الإجابة
    وقبل تسليم ``VerifiedResponse`` إلى Service 5.

    Parameters
    ----------
    spans:
        الأدلة المُسترجعة فعلًا من Service 2 (``EvidenceSpan`` أو dict).
        أي citation خارج هذه المجموعة = id مخترَع = رفض.
    config:
        عتبات وخيارات الفحص.
    entailment_fn:
        اختياري: ``(premise, hypothesis) -> float in [0,1]`` — نقطة ربط
        نموذج NLI (mDeBERTa) أو ``NLIVerifier`` الحالي.
    """

    def __init__(
        self,
        spans: Iterable[Any],
        config: CheckerConfig | None = None,
        entailment_fn: Callable[[str, str], float] | None = None,
    ) -> None:
        self.config = config or CheckerConfig()
        self.entailment_fn = entailment_fn
        self._spans: dict[str, EvidenceSpan] = {}
        self._registry_errors: list[RejectReason] = []
        for raw in spans:
            span = EvidenceSpan.coerce(raw)
            if span.span_id in self._spans:
                # id مكرر بمحتوى مختلف = سجل ملوّث؛ لا نثق بأي citation له
                if self._spans[span.span_id].content_text != span.content_text:
                    self._registry_errors.append(RejectReason.DUPLICATE_SPAN_ID)
                continue
            self._spans[span.span_id] = span

    # -- public API ---------------------------------------------------------

    def check_claims(self, claims: Iterable[Any]) -> CheckReport:
        """Check every claim against the evidence registry."""
        verdicts = [self._check_one(Claim.coerce(c)) for c in claims]
        return CheckReport(
            verdicts=verdicts, registry_errors=list(self._registry_errors)
        )

    def check_answer(self, answer: str) -> CheckReport:
        """
        فحص إجابة نصية فيها citations مضمّنة بصيغة ``[span_id]``.
        كل جملة ادعاء مستقل؛ جملة بلا citation تُرفض (عدا الإعفاءات:
        الامتناع الصريح والتحيات والعناوين).
        """
        claims: list[Claim] = []
        for sentence in self._split_sentences(answer):
            cited = tuple(re.findall(r"\[([^\[\]\s]+)\]", sentence))
            text = re.sub(r"\[[^\[\]]+\]", "", sentence).strip(" .")
            if not text or self._is_exempt(text):
                continue
            claims.append(Claim(statement=text, cited_span_ids=cited))
        return self.check_claims(claims)

    # -- internals ----------------------------------------------------------

    def _is_exempt(self, text: str) -> bool:
        if text.startswith("#") or text.endswith(":") and len(text.split()) <= 4:
            return True  # عنوان
        return any(
            re.search(p, text, re.IGNORECASE) for p in self.config.exempt_patterns
        )

    @staticmethod
    def _split_sentences(answer: str) -> list[str]:
        parts = re.split(r"(?<=[.!؟?])\s+|\n+", answer or "")
        return [p.strip() for p in parts if p.strip()]

    def _check_one(self, claim: Claim) -> ClaimVerdict:
        cfg = self.config
        reasons: list[RejectReason] = []
        details: list[str] = []

        if not claim.statement.strip():
            return ClaimVerdict(
                claim, False, [RejectReason.EMPTY_CLAIM], detail="empty statement"
            )
        if not claim.cited_span_ids:
            return ClaimVerdict(
                claim, False, [RejectReason.NO_CITATION], detail="claim has no citation"
            )

        # 1) Structural: every cited span must exist and be usable.
        valid: list[EvidenceSpan] = []
        for span_id in claim.cited_span_ids:
            span = self._spans.get(span_id)
            if span is None:
                reasons.append(RejectReason.UNKNOWN_SPAN)
                details.append(f"unknown span_id={span_id!r}")
            elif not span.content_text.strip():
                reasons.append(RejectReason.EMPTY_SPAN)
                details.append(f"span {span_id!r} has no content")
            elif (
                cfg.expected_lecture_id
                and span.lecture_id
                and span.lecture_id != cfg.expected_lecture_id
            ):
                reasons.append(RejectReason.WRONG_LECTURE)
                details.append(f"span {span_id!r} from lecture {span.lecture_id!r}")
            elif not cfg.allow_summary_spans and span.hierarchy_level >= 2:
                reasons.append(RejectReason.SUMMARY_ONLY)
                details.append(f"span {span_id!r} is a RAPTOR summary")
            else:
                valid.append(span)
        if not valid:
            return ClaimVerdict(claim, False, reasons, detail="; ".join(details))

        evidence_text = "\n".join(s.content_text for s in valid)

        # 2) Span integrity: quote / offsets must match the span verbatim.
        if claim.quote:
            target = self._spans.get(claim.quote_span_id or "")
            haystacks = (
                [target.content_text] if target else [s.content_text for s in valid]
            )
            if not any(
                normalize_text(claim.quote) in normalize_text(h) for h in haystacks
            ):
                reasons.append(RejectReason.QUOTE_NOT_IN_SPAN)
                details.append("quote not found verbatim in cited span")
            if claim.char_start is not None and claim.char_end is not None:
                src = (target or valid[0]).content_text
                if not (
                    0 <= claim.char_start <= claim.char_end <= len(src)
                ) or normalize_text(
                    src[claim.char_start : claim.char_end]
                ) != normalize_text(claim.quote):
                    reasons.append(RejectReason.OFFSET_MISMATCH)
                    details.append("char offsets do not match quote")

        # 3) Support: lexical coverage + numbers + negation.
        claim_tokens = content_tokens(claim.statement)
        evidence_tokens = set(content_tokens(evidence_text))
        support = (
            (sum(t in evidence_tokens for t in claim_tokens) / len(claim_tokens))
            if claim_tokens
            else 1.0
        )
        if support < cfg.min_support:
            reasons.append(RejectReason.UNSUPPORTED)
            details.append(f"support {support:.2f} < {cfg.min_support:.2f}")

        if cfg.require_numbers_in_evidence:
            missing = [
                n
                for n in extract_numbers(claim.statement)
                if n not in extract_numbers(evidence_text)
            ]
            if missing:
                reasons.append(RejectReason.NUMBER_NOT_IN_EVIDENCE)
                details.append(f"numbers absent from evidence: {missing}")

        # نفي في الادعاء غير موجود في الدليل (أو العكس) = قلب للمعنى غالبًا
        if (
            cfg.check_negation
            and _has_negation(claim.statement)
            and not _has_negation(evidence_text)
        ):
            reasons.append(RejectReason.NEGATION_MISMATCH)
            details.append("claim negates, evidence does not")

        # 4) Optional entailment (NLI) — the semantic layer.
        entailment: float | None = None
        if self.entailment_fn is not None:
            entailment = float(self.entailment_fn(evidence_text, claim.statement))
            if entailment < cfg.entailment_threshold:
                reasons.append(RejectReason.NOT_ENTAILED)
                details.append(
                    f"entailment {entailment:.2f} < {cfg.entailment_threshold:.2f}"
                )

        return ClaimVerdict(
            claim=claim,
            accepted=not reasons,
            reasons=reasons,
            support_score=round(support, 4),
            entailment_score=entailment,
            valid_span_ids=[s.span_id for s in valid],
            detail="; ".join(details),
        )
