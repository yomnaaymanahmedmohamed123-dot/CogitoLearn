# add11 — Item Analysis: صعوبة وتمييز بنود الاختبار

تحليل بنود كلاسيكي (Classical Test Theory) على مستوى **الاختبار كله**:
تُدخل مصفوفة إجابات الطلاب، فيخرج لكل بند مؤشر صعوبة وتمييز وحكم جودة
بأسباب عربية، وللاختبار كله معامل ثبات وخطأ قياس.

> إضافة مستقلة في `integrated_additions/` — **لا تعدّل أي ملف أصلي** في
> `simulator_impl/`. الاندماج مع Service 4 موصوف أدناه كخطوات لاحقة
> اختيارية، ولم يُنفَّذ منها شيء.

## ما الجديد مقارنة بالموجود أصلًا؟

في الأصل `services/4_adaptive_pedagogy/bloom_engine/item_analysis.py`
يحلّل **بندًا واحدًا** بتمييز point-biserial غير مصحّح (البند داخل
المجموع الذي يُقارن به) وبمعدلات اختيار المشتتات فقط. هذه الإضافة:

| القدرة | الأصل | add11 |
|---|---|---|
| المدخل | بند + اختيارات + مجموع جاهز من المستدعي | مصفوفة طلاب × بنود كاملة (درجات أو اختيارات) |
| التمييز | point-biserial ضد المجموع الكلي | **مصحّح** ضد باقي الاختبار (rest score) + مؤشر D للمجموعتين العليا/الدنيا 27% |
| الثبات | — | Cronbach's alpha + KR-20 + alpha-if-item-deleted + SEM |
| المشتتات | معدل اختيار، وكشف <5% | + point-biserial لكل خيار: كشف مشتت يجذب **الأقوياء** واشتباه خطأ المفتاح `KEY_SUSPECT` |
| الدرجات الجزئية / المفقود | — | `max_scores` لكل بند، و`None` للإجابة المفقودة |
| جسر IRT | — | بذرة (a, b) لكل بند لتسخين معايرة 2PL في `irt_engine` |

العتبات الافتراضية مطابقة لـ `config.py` في Service 4
(`ITEM_DIFFICULTY_IDEAL_MIN/MAX = 0.30/0.80`،
`ITEM_DISCRIMINATION_GOOD/POOR = 0.30/0.10`) حتى لا تتعارض الأحكام.

## الملفات

```
add11_item_analysis/
├── item_analysis.py       # الموديول (stdlib فقط، حتمي، بلا I/O)
├── __init__.py            # تصدير الواجهة العامة
├── test_item_analysis.py  # 29 اختبار pytest بقيم محسوبة يدويًا
├── example.py             # ديمو: 40 طالبًا، 5 بنود، واحد بمفتاح خاطئ
└── README.md              # هذا الملف
```

## التشغيل

```bash
cd ~/workspace/cogitolearn_paper/integrated_additions/add11_item_analysis
python3 example.py
python3 -m pytest test_item_analysis.py -q   # يحتاج pytest في البيئة
```

ملحوظة بيئة: `pytest` غير مثبّت على بايثون النظام هنا؛ شُغّلت الاختبارات
بتثبيت مؤقت في `/tmp` (`pip3 install --target /tmp/add11_pkgs pytest` ثم
`PYTHONPATH=/tmp/add11_pkgs`) — النتيجة: **29 passed**. في بيئة المشروع
العادية (`.venv` حسب README الخاص بـ Service 4) يكفي الأمر المباشر.

## الاستخدام

```python
from item_analysis import analyze_choices, analyze_responses, seed_irt_parameters

# (أ) اختيارات MCQ: صف لكل طالب، عمود لكل بند، None = ترك السؤال
result = analyze_choices(
    choices=[["A", "B", None], ["C", "B", "A"], ...],
    answer_key=["A", "B", "C"],
    item_ids=["q1", "q2", "q3"],
    option_ids=[["A", "B", "C", "D"]] * 3,  # اختياري: يكشف الخيارات الميتة
)

# (ب) درجات مباشرة، مع درجات جزئية (بند مقالي من 4 مثلًا)
result = analyze_responses(
    scores=[[1, 3.5], [0, 2], ...],
    item_ids=["mcq1", "essay1"],
    max_scores=[1, 4],
)

print(result.cronbach_alpha, result.kr20, result.sem, result.verdict_counts)
for item in result.flagged_items():  # الأسوأ أولًا
    print(
        item.item_id,
        item.difficulty,
        item.corrected_point_biserial,
        item.verdict,
        item.flags,
    )
    for reason in item.reasons:  # أسباب عربية جاهزة للمعلم
        print("  -", reason)
print(seed_irt_parameters(result.items[0]))  # {'discrimination_a':…, 'difficulty_b':…}
report = result.to_dict()  # JSON-ready
```

## دليل العمل: قراءة النتائج

### لكل بند

| المؤشر | المعنى | قراءته |
|---|---|---|
| `difficulty` (p) | نسبة الإجابة الصحيحة (أو متوسط الدرجة ÷ الدرجة القصوى) | المثالي 0.30–0.80؛ أعلى = أسهل. >0.95 أو <0.10 يستدعي المراجعة |
| `corrected_point_biserial` (r) | ارتباط البند بباقي الاختبار | ≥0.30 جيد؛ 0.10–0.30 حدّي؛ <0.10 ضعيف؛ **سالب = الأقوياء يخطئون أكثر، غالبًا خطأ مفتاح** |
| `upper_lower_d` (D) | فرق نسبة النجاح بين أعلى 27% وأدنى 27% | ≥0.20 مقبول عمليًا؛ قريب من الصفر = لا يفرّق |
| `alpha_if_deleted` | ثبات الاختبار لو حُذف البند | لو أعلى من ألفا الكلي بفارق >0.02 فالبند يضرّ الثبات |
| خيارات `options[]` | معدل كل خيار وارتباطه بباقي الاختبار | مشتت <5% ميت؛ مشتت بارتباط موجب يجذب الأقوياء (غموض/مفتاح مشتبه) |

### الحكم `verdict`

- `RETAIN` — صعوبة وتمييز ومشتتات في النطاق السليم.
- `REVISE` — مشكلة قابلة للإصلاح (سهل/صعب جدًا، تمييز حدّي، مشتت ميت…).
- `DISCARD` — تمييز سالب أو `KEY_SUSPECT`: لا يُستخدم قبل فحص المفتاح.
- `INSUFFICIENT_DATA` — أقل من 10 مجيبين: لا حكم، المؤشرات تُعرض فقط.

### للاختبار كله

- `cronbach_alpha` / `kr20`: الثبات (KR-20 للبنود الثنائية فقط، ويساوي
  ألفا حسابيًا فيها). إرشاديًا: ≥0.80 جيد لاختبار صفّي، 0.70–0.80 مقبول،
  أقل من ذلك راجع البنود المعلَّمة أولًا قبل إلقاء اللوم على الطلاب.
- `sem`: الخطأ المعياري للقياس بنفس وحدة الدرجة؛ درجة الطالب الحقيقية
  غالبًا داخل ±SEM من درجته المرصودة.
- `warnings`: عيّنة صغيرة (<30: المؤشرات غير مستقرة)، أو حساب الثبات
  على حالات مكتملة أقل من عدد الطلاب بسبب إجابات مفقودة.

### حدود يجب معرفتها

- الصعوبة المثالية تعتمد على الغرض: اختبار إتقان (mastery) قد يقصد
  p مرتفعة، واختبار انتقاء قد يقصد p قرب 0.50. العتبات قابلة للضبط
  عبر `ItemAnalysisConfig`.
- ألفا يرتفع بعدد البنود وتشابهها؛ ألفا عالٍ لا يعني صدق المحتوى.
- بذرة IRT تقريب لبدء المعايرة فقط (`b = ln((1-p)/p)`،
  `a = 1.702·r/√(1−r²)` مقصوصة على حدود Service 4: a∈[0.1,3]،
  b∈[−4,4]) — ليست معايرة، ولا تُستخدم لاتخاذ قرار عن طالب.
- الاتفاقات الحسابية (تباين مجتمع، حالات مكتملة للثبات، كسر تعادل
  المجموعتين بترتيب الصفوف) موثقة في رأس `item_analysis.py`.

## الاندماج مع Service 4 (مقترح، غير منفَّذ)

1. **الموضع**: نسخ `item_analysis.py` إلى
   `services/4_adaptive_pedagogy/bloom_engine/item_analysis_v2.py`
   (إبقاء الأصل كما هو لتوافق الاختبارات الحالية)، أو استيراده من
   `additions_wave` أثناء التجربة.
2. **من بنك الأسئلة إلى المدخل**: من `MCQQuestion` في
   `common/contracts.py` يُبنى المفتاح وخيارات كل بند، ومن إجابات
   الطلاب المسجلة تُبنى مصفوفة `choices`:

   ```python
   key = [next(o.option_id for o in q.options if o.is_correct) for q in questions]
   opts = [[o.option_id for o in q.options] for q in questions]
   result = analyze_choices(
       choices, key, item_ids=[q.item_id for q in questions], option_ids=opts
   )
   ```
3. **المنسّق**: إضافة طريقة اختيارية في `PedagogyCoordinator` مثل
   `analyze_item_bank(questions, choices)` تعيد `TestAnalysis`، دون
   تغيير أي واجهة قائمة. البنود `DISCARD` تُستبعد من تحديثات BKT
   ومن بنك CAT حتى تُراجع، لأن إجاباتها تلوّث تقدير الإتقان.
4. **جسر IRT**: تمرير `seed_irt_parameters(item)` إلى
   `IRTItem(item_id, concept_id, discrimination=a, difficulty=b)` كنقطة
   بدء لـ `irt_engine.ItemCalibrator.calibrate` بدل a=1, b=0 للجميع.
5. **المفاهيم الخاطئة**: ربط خيار مشتت معلَّم
   (`DISTRACTOR_ATTRACTS_STRONG`) بـ `misconception_id` الخاص به في
   `MCQOption` يفرّق بين «مشتت يجذب الأقوياء لغموضه» و«مفهوم خاطئ
   حقيقي منتشر» — الثاني معلومة تعليمية لا عيب بند بالضرورة.
6. **الاختبارات عند النقل**: نقل `test_item_analysis.py` إلى
   `services/4_adaptive_pedagogy/tests/` وتعديل سطر الاستيراد فقط.

## التحقق

- `example.py`: يكشف البند ذا المفتاح الخاطئ (`q5`: r=−0.87،
  `KEY_SUSPECT`، حكم `DISCARD`، وحذفه يرفع ألفا من 0.13 إلى 0.84).
- `pytest`: 29 اختبارًا ناجحًا، منها قيم يدوية (p وD ومعدلات مشتتات)،
  ألفا=1 للبنود المتطابقة وألفا=0 للمستقلة، مساواة KR-20 بألفا،
  المفقود، الدرجات الجزئية، ورفض المصفوفات غير الصالحة.
