# إضافة 13 — Grounding Citation Checker

**القاعدة: كل ادعاء (claim) في إجابة الـ LLM لازم يكون له span دليل صالح،
وإلا الإجابة تُرفض** (أو يُحذف الادعاء المرفوض في وضع partial).

دي طبقة تحقق **حتمية (deterministic) بدون LLM وبدون مكتبات خارجية**
(stdlib فقط)، تكمّل `NLIVerifier` الحالي في Service 3 ولا تستبدله:
الـ NLI يسأل «هل المعنى مشتق من السياق؟» — والـ Citation Checker يسأل
قبله «هل كل ادعاء مربوط أصلًا بدليل حقيقي مُسترجع، وهل الربط ده سليم؟»

> لم يُعدَّل أي ملف أصلي. هذه الإضافة قائمة بذاتها في هذا المجلد،
> والاندماج في Service 3 موصوف أدناه كخطوات تطبيق لاحقة.

## الملفات

| الملف | الدور |
|---|---|
| `citation_checker.py` | الوحدة كاملة: `CitationChecker`, `Claim`, `EvidenceSpan`, `CheckerConfig`, `CheckReport` |
| `test_citation_checker.py` | 26 اختبار pytest |
| `demo.py` | دليل عمل قابل للتشغيل |
| `__init__.py` | إعادة تصدير الواجهة العامة |

## طبقات الفحص الأربع

1. **Structural** — الادعاء غير فارغ، وله citation واحد على الأقل، وكل
   `span_id` مُستشهَد به موجود فعلًا في الأدلة المُسترجعة من Service 2
   (id مخترَع = رفض)، ومحتوى الـ span غير فارغ، وينتمي للمحاضرة المتوقعة
   إن حُدّدت (`expected_lecture_id`)، وليس ملخص RAPTOR فقط إن مُنع ذلك
   (`allow_summary_spans=False`). سجل أدلة فيه id مكرر بمحتوى مختلف
   يُسمَّم كله (`duplicate_span_id`) فلا يُقبَل أي شيء منه.
2. **Span integrity** — إن أرفق الادعاء اقتباسًا حرفيًا (`quote`) أو إزاحات
   (`char_start/char_end`)، لازم الاقتباس يوجد حرفيًا داخل الـ span
   (بعد توحيد التشكيل/الهمزات/الأرقام العربية) والإزاحات تطابقه بالضبط.
3. **Support** — دعم معجمي: نسبة كلمات محتوى الادعاء الموجودة في الدليل
   ≥ `min_support` (افتراضي 0.5)؛ **كل رقم في الادعاء لازم يظهر في الدليل**
   (0.5 بدل 0.01 = رفض مهما كان التشابه عاليًا، والأرقام العربية ٠٫٠١
   تُطابَق مع 0.01)؛ ونفي في الادعاء غير موجود في الدليل = رفض
   (قلب معنى). التوحيد عربي/إنجليزي: تشكيل، همزات، ة/ه، ى/ي، أرقام مشرقية.
4. **Entailment (اختياري)** — حقن `entailment_fn(premise, hypothesis) -> float`
   لربط نموذج NLI (mDeBERTa) كطبقة دلالية فوق الفحص الحتمي.

أسباب الرفض مرمّزة (`RejectReason`): `no_citation`, `unknown_span`,
`empty_span`, `empty_claim`, `wrong_lecture`, `summary_only`,
`quote_not_in_span`, `offset_mismatch`, `unsupported`,
`number_not_in_evidence`, `negation_mismatch`, `not_entailed`,
`duplicate_span_id`.

المخرجات متوافقة مع `common/contracts.py` بدون استيراده:
`report.status()` يعيد `VERIFIED` / `PARTIALLY_GROUNDED` / `ABSTAINED`
(قيم `VerifiedResponse.status`)، و`report.faithfulness_score` نسبة
الادعاءات المقبولة، و`report.grounded_answer()` الإجابة بعد حذف المرفوض.
المدخلات تقبل كائنات `EvidenceSpan`/`AtomicClaim` الأصلية أو dicts
بنفس أسماء الحقول (`span_id`, `content_text`, `statement`, `cited_span_ids`).

## الاستخدام

```python
from citation_checker import CitationChecker, CheckerConfig

checker = CitationChecker(
    spans,  # EvidenceSpan[] من Service 2
    CheckerConfig(expected_lecture_id="lec-1", min_support=0.5),
    entailment_fn=None,  # أو دالة NLI
)

# أ) من ادعاءات ذرية مهيكلة
report = checker.check_claims(
    [
        {
            "statement": "الانحدار الخطي يتنبأ بقيمة مستمرة",
            "cited_span_ids": ["lec1-chunk-7"],
        },
    ]
)

# ب) أو من نص إجابة فيه citations مضمّنة [span_id] — كل جملة ادعاء
report = checker.check_answer(answer_text)

if report.accepted:  # كل ادعاء له دليل صالح
    deliver(answer)
elif report.status() == "PARTIALLY_GROUNDED":
    deliver(report.grounded_answer())  # أو أعد التوليد strict
else:
    abstain()  # «المعلومة دي مش موجودة في المحاضرة»
```

جُمل الامتناع الصريح والتحيات والعناوين معفاة من الـ citation في
`check_answer` (قابلة للتوسيع عبر `CheckerConfig.exempt_patterns`)،
لكن إجابة بلا أي ادعاء **لا تُقبَل** (`accepted=False`).

## الاندماج في Service 3 (`3_router_and_verifier`)

الموضع الطبيعي: `verifiers/citation_checker.py` بجانب `nli_verifier.py`،
وبوابة إضافية داخل `RAGEngine.ask()` بجانب `self.verifier.verify(...)`.
ثلاث خطوات (لم تُطبَّق على الأصل — هذا وصف التطبيق):

**1) اطلب citations في البرومبت.** السياق الحالي يُبنى في
`build_context()` بصيغة `[Chunk {chunk_id}]`؛ أضف إلى `QA_PROMPT`:

```
Cite every sentence with the chunk id it comes from, like [chunk_id].
A sentence without a citation will be rejected.
```

**2) ابنِ سجل الأدلة من نقاط الاسترجاع نفسها** (لا من نص السياق):

```python
from .verifiers.citation_checker import CitationChecker, EvidenceSpan

spans = [
    EvidenceSpan(
        span_id=str(p.payload.get("chunk_id")),
        content_text=p.payload.get("text", ""),
        lecture_id=p.payload.get("lecture_id"),
    )
    for p in points
]
report = CitationChecker(spans).check_answer(answer)
```

**3) اجعل القبول شرطًا مزدوجًا** في حلقة المحاولتين الحالية في `ask()`
(المحاولة الثانية strict موجودة أصلًا — تصلح كإعادة توليد عند الرفض):

```python
check = self.verifier.verify(question, answer, context)
if check["grounded"] and report.accepted:
    return {..., "verified": True,
            "faithfulness_score": report.faithfulness_score,
            "sources": sorted({sid for v in report.verdicts
                               for sid in v.valid_span_ids})}
# وإلا: المحاولة التالية strict، ثم NOT_AVAILABLE (امتناع) كما هو الآن
```

عند بناء `VerifiedResponse` لاحقًا: `status=report.status()`،
و`faithfulness_score=report.faithfulness_score`، وكل `ClaimVerdict`
يُقابَل بـ `AtomicClaim(statement, cited_span_ids=valid_span_ids,
is_entailed=accepted)`.

ملحوظة: مسار `summarize_all` الحالي يتخطى التحقق
(`verified: "skipped (full lecture)"`) — يبقى كما هو، أو يُفحص بنفس
البوابة مع `allow_summary_spans=True` إن أُريد تشديده.

## دليل العمل (مُشغَّل فعليًا)

```bash
cd integrated_additions/add13_citation_checker
python -m pytest -q test_citation_checker.py
python demo.py
```

ناتج الاختبارات:

```
..........................                                               [100%]
26 passed in 0.38s
```

ناتج `demo.py` — إجابة فيها ادعاء مدعوم، وادعاء برقم مخترع (0.5 بدل 0.01
رغم دعم معجمي 0.83)، وادعاء بلا مصدر:

```
[ACCEPT] support=1.00 reasons=- :: الانحدار الخطي يتنبأ بقيمة مستمرة
[REJECT] support=0.83 reasons=number_not_in_evidence :: Gradient descent uses learning rate 0.5 for 100 epochs
[REJECT] support=0.00 reasons=no_citation :: وهو أسرع خوارزمية في العالم

accepted=False status=PARTIALLY_GROUNDED faithfulness=0.33
grounded_answer: الانحدار الخطي يتنبأ بقيمة مستمرة
```

## حدود صريحة

- الدعم المعجمي ليس فهمًا دلاليًا: إعادة صياغة بمرادفات بعيدة قد تُرفَض
  خطأً (خفّض `min_support` أو احقن `entailment_fn`)، وادعاء مركّب من
  كلمات الدليل بمعنى مختلف قد يمرّ معجميًا — لهذا تبقى طبقة NLI مطلوبة،
  والبوابتان معًا (AND) لا واحدة بدل الأخرى.
- فحص النفي أحادي الاتجاه عمدًا (نفي في الادعاء غير موجود في الدليل)؛
  نفي داخل chunk طويل لا يرفض ادعاءً موجبًا، تجنبًا لرفض كاذب.
- تقسيم الجُمل في `check_answer` بسيط (نقطة/؟/سطر جديد)؛ الادعاءات
  المهيكلة عبر `check_claims` هي المسار الأدق عند توفرها.
- لا يتحقق من صحة الدليل نفسه (جودة الاسترجاع مسؤولية Service 2)،
  بل من أن كل ادعاء مربوط بدليل مُسترجع فعلي وسليم الربط.
