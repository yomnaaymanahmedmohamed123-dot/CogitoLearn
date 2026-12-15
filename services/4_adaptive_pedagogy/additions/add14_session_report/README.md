# add14 — Session Report Builder (تقرير جلسة موحّد)

إضافة مستقلة لـ CogitoLearn: تجمع نتائج جلسة واحدة من ثلاث عائلات في تقرير واحد.

- نتائج الاختيار من متعدد (MCQ): الدقة الكلية، الدقة لكل مستوى بلوم، والمفاهيم الخاطئة المتكررة.
- نتائج الأسئلة المقالية: المتوسط، عدد الناجحين عند حد 70%، ومتوسط كل معيار تقييم وأضعف معيار.
- لقطات الإتقان (BKT): قبل الجلسة وبعدها، عدد المتقَن / قيد التعلم / غير المتقَن، المفاهيم التي أُتقنت حديثًا، والمفاهيم المتراجعة.

ثم تُدمج العائلات الثلاث لكل مفهوم على حدة، وتُحسب نتيجة عامة موزونة، وتُولَّد نقاط قوة وضعف وتوصيات عربية بقواعد حتمية (بدون أي استدعاء LLM).

الأصل لم يُعدَّل: لا ملف في `simulator_impl/` تغيّر. هذه الإضافة مجلد جديد فقط، ودمجها قرار المنسّق.

## الملفات

- `session_report.py` — الـ module كله (مدخلات، adapters، builder، تقرير، Markdown وJSON).
- `__init__.py` — التصديرات العامة.
- `example.py` — مثال شغّال ببيانات تجريبية.
- `test_session_report.py` — 11 اختبار pytest.

## التشغيل

الـ module يعتمد على المكتبة القياسية فقط (dataclasses)، فلا يحتاج pydantic ولا أي حزمة جديدة.

```bash
cd integrated_additions/add14_session_report
python3 example.py
python3 -m pytest -q test_session_report.py
```

النتيجة المتحقق منها عند التسليم: `11 passed`.

ملحوظة بيئة: على هذه الآلة pytest مثبّت في user site غير المفعّل، فشُغّل بـ
`PYTHONPATH=$HOME/.local/lib/python3.12/site-packages python3 -m pytest -q -p no:cacheprovider test_session_report.py`
وفي بيئة المشروع العادية يكفي الأمر العادي لأن `pytest>=8.1.0` موجود أصلًا في `requirements.txt`.

## دليل العمل (كيف يُستخدم)

### 1) أبسط طريق: dataclasses الإضافة نفسها

```python
from session_report import EssayResult, MasterySnapshot, McqResult, SessionReportBuilder

report = SessionReportBuilder().build(
    student_id="student-1",
    session_id="session-01",
    concept_names_ar={"c_loops": "الحلقات"},
    mcq_results=[McqResult("q1", "c_loops", True, bloom_level="APPLY")],
    essay_results=[EssayResult("e1", "c_loops", 88.0)],
    mastery=[MasterySnapshot("c_loops", p_mastery_after=0.97, p_mastery_before=0.80)],
)
print(report.to_markdown())  # للطالب
payload = report.to_dict()  # للواجهة أو التخزين
```

### 2) قواعد الإدخال التي يجب معرفتها

- `EssayResult.score_percent` من 0 إلى 100، مطابقة لـ `score_percentage` في الأصل، وليست من 0 إلى 1. القيم خارج النطاق تُرفض بـ `ValueError` بدل أن تُصحَّح بصمت.
- `p_mastery` من 0 إلى 1. عتبات التصنيف نفس عتبات `BKTUpdater`: متقَن عند 0.95 فأكثر، قيد التعلم عند 0.50 فأكثر، وغير ذلك غير متقَن.
- أي عائلة يمكن أن تغيب: جلسة MCQ فقط تعطي تقريرًا صحيحًا، والأوزان تُعاد معايرتها على العائلات الموجودة فقط.
- الجلسة الفارغة تمامًا تُرفض بـ `ValueError`، حتى لا يبدو «لا بيانات» وكأنه نتيجة صفر حقيقية.
- الأوزان الافتراضية: MCQ ‏0.45، مقالي 0.35، إتقان 0.20. مكوّن الإتقان هو متوسط الإتقان بعد الجلسة (الحالة)، لا مقدار التغيّر، حتى لا يُعاقَب طالب دخل متقنًا أصلًا؛ والتغيّر يُعرض منفصلًا في التقرير. التخصيص عبر `ReportWeights(mcq=..., essay=..., mastery=...)`.

### 3) ما يلتقطه التقرير ولا تلتقطه التقارير المنفصلة

- تباين التمييز والاستدعاء: مفهوم دقته في MCQ عند 80% فأكثر ومتوسطه المقالي دون 70% يُعلَّم صراحة («تمييز جيد لكن استدعاء ضعيف») مع توصية بأسئلة مقالية قصيرة من الذاكرة.
- مفهوم خاطئ تكرر مرتين فأكثر في نفس الجلسة يُرفع كنقطة ضعف مع توصية علاج، لا مجرد عدّاد.
- تراجع إتقان بمقدار 0.10 فأكثر خلال الجلسة يُعلَّم ويُوصى بمراجعة FSRS قريبة قبل مفاهيم جديدة.

## اندماج المنسّق (PedagogyCoordinator)

الـ adapters تقبل ثلاث صور للإدخال دون تحويل يدوي: dataclasses الإضافة، أو `dict` (مثل ناتج `model_dump()`)، أو أي object بخصائص مطابقة (نماذج pydantic في المنسّق نفسها). لذلك الاندماج لا يحتاج تعديل أي توقيع موجود؛ يُضاف تجميع في نهاية الجلسة فقط.

```python
# في بداية الجلسة: التقط الإتقان قبل أي إجابة
mastery_before = {
    cid: coordinator.get_student_mastery(student_id, cid).bkt_p_mastery
    for cid in session_concept_ids
}

mcq_feedbacks, essay_feedbacks = [], []
# أثناء الجلسة، كما هو موجود أصلًا:
#   mcq_feedbacks.append(coordinator.process_mcq_response(student_id, question, option_id))
#   essay_feedbacks.append(coordinator.process_essay_response(student_id, question, answer))

# في نهاية الجلسة:
report = SessionReportBuilder().build(
    student_id=student_id,
    session_id=session_id,
    mcq_results=mcq_feedbacks,  # ResponseFeedback كما هي
    essay_results=essay_feedbacks,  # EssayFeedback كما هي (تقرأ .evaluation)
    mastery=[
        coordinator.get_student_mastery(student_id, cid) for cid in session_concept_ids
    ],  # StudentConceptMastery كما هي
    mastery_before=mastery_before,
    concept_names_ar=concept_names_ar,
)
```

ثلاث ملحوظات اندماج دقيقة:

1. `ResponseFeedback` في الأصل لا يحمل `bloom_level`، فبدون إثراء ستظهر كل أسئلة MCQ تحت `UNSPECIFIED` في تفصيل بلوم. للإثراء مرّر dict مدمجًا:
   `{**feedback.model_dump(), "bloom_level": question.bloom_level.value}`
2. `EssayFeedback.evaluation.criterion_scores` درجات خام بلا حدود قصوى لكل معيار، فمتوسطات المعايير في التقرير تكون خامًا ما لم تمرّر `criterion_max` من `question.rubric` عبر `EssayResult` صريحة. ترتيب «أضعف معيار» عندها تقريبي إن اختلفت المقاييس.
3. العلاقة بتقرير المنسّق الموجود: `get_unified_student_report` تقرير حالة تراكمي عبر كل المفاهيم (BKT + IRT + FSRS + تشخيصات)، بينما هذه الإضافة تقرير جلسة واحدة بأدائها الفعلي (MCQ + مقالي + تغيّر إتقان). يكملان بعضهما ولا يستبدل أحدهما الآخر؛ مكان العرض الطبيعي لهذه الإضافة هو شاشة نهاية الجلسة في Service 5، و`to_dict()` جاهز كـ payload لها.

## حدود معروفة

- لا يقرأ ولا يكتب أي حالة: لا BKT ولا FSRS ولا قاعدة بيانات. من يجمع المدخلات مسؤول عن حفظ التقرير إن أراد.
- التوصيات قواعد حتمية مكتوبة يدويًا، ليست مولّدة؛ تغطي الحالات المذكورة أعلاه فقط، وعند غياب أي حالة تخرج توصية عامة واحدة.
- `response_time_sec` مقبول في `McqResult` ومحفوظ، لكنه لا يدخل أي حساب حاليًا.
