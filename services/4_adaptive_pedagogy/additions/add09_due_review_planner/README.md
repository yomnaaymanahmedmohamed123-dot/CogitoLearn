# add09 — Due Review Planner

ترتيب مراجعات FSRS المستحقة بالأولوية، وبناء جلسة مراجعة ضمن حدود واقعية
(عدد / زمن / بطاقات جديدة)، مع سبب مفسِّر لكل ترتيب.

إضافة مستقلة: مكتبة قياسية فقط، لا تعدّل أي ملف أصلي، ولا تغيّر حالة FSRS.
تحديث الاستقرار/الصعوبة والموعد التالي يبقى عمل `schedule_review` الحالي
بعد أن يقيّم الطالب المراجعة فعليًا.

## الملفات

| الملف | الدور |
|---|---|
| `due_review_planner.py` | الموديول: `get_due_reviews` + `plan_session` + `PlannerConfig` |
| `__init__.py` | إعادة تصدير الواجهة العامة |
| `test_due_review_planner.py` | 19 اختبار pytest |
| `README.md` | هذا الدليل |

## لماذا؟ الفجوة في الأصل

`FSRSScheduler.get_due_concepts` في
`simulator_impl/services/4_adaptive_pedagogy/fsrs_scheduler/memory_optimizer.py`
يصفّي المستحقّ فقط ويُرجعه بترتيب الإدخال. عند تراكم المراجعات لا يعرف
الطالب ولا الواجهة: ما الأخطر نسيانًا؟ وكم يكفي اليوم؟ وما الذي يتأجل؟

## منهج الأولوية

لكل مفهوم مستحقّ درجة من 0 إلى 100:

- **خطر النسيان (وزن 0.50):** من قابلية الاسترجاع الحالية
  `R = (1 + elapsed / (9*S))^-1` — نفس معادلة المُجدوِل الحالي.
  الزمن المنقضي من `last_review_at` إن توفّر، وإلا تقديرًا:
  فترة الاحتفاظ المستهدف `9S(1/0.90 − 1)` زائد أيام التأخير،
  ويُعلَّم ذلك في `reasons` بـ `elapsed_estimated_from_due_date`.
- **التأخير النسبي (0.25):** `1 − exp(−overdue_days / S)` — يوم تأخير
  لبطاقة استقرارها يوم واحد أخطر منه لبطاقة استقرارها 60 يومًا.
- **الصعوبة (0.10):** `(fsrs_difficulty − 1) / 9`.
- **فجوة الإتقان (0.15):** `1 − bkt_p_mastery` إن توفّرت، وإلا قيمة
  محايدة 0.5 حتى لا يُعاقَب مفهوم لغياب بيانات BKT.
- **البطاقة الجديدة** (`next_review_due=None`): درجة ثابتة 25 افتراضيًا،
  فتأتي بعد المتأخر الخطر وقبل المستحقّ السهل حديث الاستحقاق.

التصنيف `bucket`: ‏`critical` عند `R < 0.70`، ثم `overdue` (تأخير ≥ يوم)،
`due`، `new`، و`upcoming` لما يستحقّ داخل أفق اختياري. التعادل يُحسم
حتميًا: الأقدم موعدًا ثم `concept_id` أبجديًا — نفس المدخلات تعطي نفس
الترتيب دائمًا.

## الاندماج: `get_due_reviews`

المدخلات هي حالات `StudentConceptMastery` نفسها
(`simulator_impl/common/contracts.py`) دون أي تحويل — أو dicts بنفس
المفاتيح. لا حاجة لتصفية مسبقة بـ `get_due_concepts`؛ مرّر كل الحالات.

```python
from due_review_planner import get_due_reviews, plan_session, PlannerConfig

# قائمة مرتّبة جاهزة للعرض: الأخطر نسيانًا أولًا
queue = get_due_reviews(states, limit=30)
for item in queue:
    print(item.rank, item.concept_id, round(item.score, 1), item.bucket, item.reasons)

# أو جلسة كاملة بحدود: 25 دقيقة، وبطاقتان جديدتان كحد أقصى
plan = plan_session(states, max_minutes=25, max_new=2)
print(plan.summary)  # due_total / session_count / deferred_count / buckets
payload = plan.to_dict()  # JSON جاهز للواجهة أو API
```

إغلاق الحلقة مع المُجدوِل الحالي — المخطّط يرتّب، والمُجدوِل يحدّث:

```python
from fsrs_scheduler.memory_optimizer import FSRSScheduler

scheduler = FSRSScheduler(desired_retention=0.90)
for item in plan.items:
    rating = ask_student(item.concept_id)  # 1..4 من الواجهة
    updated = scheduler.schedule_review(item.state, rating)
    save(updated)  # الحفظ مسؤولية الخدمة
# plan.deferred يبقى مستحقًا للجلسة التالية، مرتّبًا كما هو
```

خيارات مفيدة:

```python
get_due_reviews(states, student_id="std1")  # طالب واحد
get_due_reviews(states, include_upcoming_days=1)  # + مستحقّ غدًا (upcoming)
cfg = PlannerConfig(weight_risk=0.7, new_card_score=10)  # ضبط الأوزان
plan_session(states, limit=20, config=cfg)
```

عند الدمج الدائم في الخدمة لاحقًا (قرار منفصل، لم يُنفَّذ هنا): يُنسخ
`due_review_planner.py` إلى `services/4_adaptive_pedagogy/fsrs_scheduler/`
ويُستورد بجانب `memory_optimizer`، وتُنقل الاختبارات إلى
`services/4_adaptive_pedagogy/tests/`. لا يتغيّر أي توقيع قائم.

## مثال مُتحقَّق منه فعليًا

أربع حالات عند 2026-12-11 12:00 UTC، جلسة `limit=3, max_new=1`:

| rank | concept | score | bucket | R |
|---|---|---|---|---|
| 1 | transformer_attention | 93.3 | critical | 0.500 |
| 2 | bkt_update | 30.4 | overdue | 0.871 |
| 3 | new_concept_rag | 25.0 | new | — |
| 4 (مؤجَّل) | fsrs_interval | 15.6 | due | 0.900 |

الملخّص: `due_total=4, session_count=3, deferred_count=1,
new_in_session=1, estimated_minutes=4.5`.

## دليل العمل اليومي

1. **بداية اليوم/الجلسة:** اجلب كل حالات الطالب ومرّرها إلى `plan_session`
   بحدود الجلسة الحقيقية (زمن متاح أو عدد). لا تعرض كل المستحقّ دفعة واحدة.
2. **اعرض `summary` أولًا:** كم مستحقًّا إجمالًا، كم في الجلسة، كم تأجّل،
   وكم `critical` — حتى يعرف الطالب حجم التراكم بلا إحباط قائمة لا نهائية.
3. **نفّذ بالترتيب:** `critical` أولًا دائمًا؛ لا تُدخل بطاقات جديدة
   (`max_new`) بينما توجد `critical` مؤجّلة — ارفع `limit`/الزمن أو
   صفِّر `max_new` ذلك اليوم.
4. **بعد كل تقييم:** حدّث الحالة بـ `schedule_review` واحفظها؛ لا تعيد
   تشغيل المخطّط داخل الجلسة نفسها إلا عند إضافة حالات جديدة.
5. **نهاية الجلسة:** `deferred` هو بداية الغد. إن تكرّر تأجيل نفس
   المفاهيم أيامًا، فالمشكلة حدود جلسة لا ترتيب: راجع `minutes_per_review`
   الفعلي أو قلّل إدخال مفاهيم جديدة مؤقتًا.
6. **مراقبة أسبوعية:** تتبّع `buckets.critical` و`deferred_count` عبر
   الأيام؛ نموّهما المستمر يعني أن معدل الإدخال يفوق طاقة المراجعة.

## حدود وافتراضات صريحة

- بلا `last_review_at` في العقد الحالي، `R` تقديرية من الموعد المستحقّ
  (مُعلَّمة في `reasons`). إضافة حقل آخر مراجعة للعقد مستقبلًا ترفع
  الدقة دون تغيير واجهة المخطّط.
- التاريخ التالف يُعامل كمستحقّ (نفس سلوك `get_due_concepts` الحالي)
  مع تنبيه `invalid_due_date_treated_as_due` بدل إخفاء المشكلة.
- التواريخ بلا منطقة زمنية تُفترض UTC.
- التكرار لنفس `(student_id, concept_id)` يُختصر للأخطر، ويُعدّ في
  `summary["duplicates_dropped"]`؛ عطّل بـ `dedupe=False` عند الحاجة.
- `max_new` سقف لا حصة: المتأخر الخطر يملأ الجلسة قبل أي جديد.
- جلسة بميزانية زمن أصغر من بطاقة واحدة تُرجع بطاقة واحدة على الأقل،
  حتى لا تتعطّل المراجعة نهائيًا.
- الدرجة أداة ترتيب نسبي داخل قائمة الطالب، ليست مقياس إتقان مطلقًا
  ولا تُقارَن بين طلاب مختلفين.

## الاختبارات

```bash
cd ~/workspace/cogitolearn_paper/integrated_additions/add09_due_review_planner
~/workspace/cogitolearn_v2/.venv/bin/pytest -q test_due_review_planner.py
# 19 passed
```

تغطي: الترتيب بخطر النسيان والتأخير النسبي للاستقرار، `critical`،
أثر BKT والصعوبة و`last_review_at`، الأوزان المخصصة، استبعاد المستقبل
وأفق `upcoming`، البطاقات الجديدة وسقفها، حدود العدد/الزمن والتأجيل،
الحتمية عند التعادل، dict وكائنات، التكرار، التاريخ التالف وnaive،
عدم تعديل المدخلات، وتسلسل JSON.
