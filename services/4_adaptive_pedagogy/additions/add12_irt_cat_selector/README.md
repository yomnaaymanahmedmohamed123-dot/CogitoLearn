# إضافة 12 — IRT CAT Next-Item Selector (2PL)

اختيار البند التالي في اختبار تكيفي محوسب (CAT): البند غير المستخدم صاحب **أعلى معلومة فيشر عند قدرة الطالب الحالية**، وفق نموذج اللوجستي ثنائي المعامل (2PL)، مع قيود تغطية محتوى وتحكم في التعرض وبنود عدوة، ونتيجة قابلة للتفسير.

> **ملاحظة صدق منهجية:** الأصل فيه أصلًا `AdaptiveItemSelector` في
> `simulator_impl/services/4_adaptive_pedagogy/irt_engine/irt_model.py`
> يختار أقصى معلومة نقطية عند θ. هذه الإضافة لا تكرره؛ تضيف ما ينقصه:
> المعلومة **المتوقعة** عبر عدم يقين θ (الخطأ المعياري SE)، وحصص المفاهيم
> (blueprint)، وسقف التعرض + اختيار عشوائي بين الأوائل (randomesque)،
> والبنود العدوة، وإرخاء قيود مُبلَّغ عنه صراحة، وقاعدة إيقاف، وتفسير
> مكتوب لكل اختيار. لم يُعدَّل أي ملف أصلي.

## الملفات

| الملف | المحتوى |
|---|---|
| `irt_cat_selector.py` | الـ module كاملًا (مكتبة قياسية فقط، بلا تبعيات) |
| `__init__.py` | إعادة تصدير الواجهة العامة |
| `test_irt_cat_selector.py` | 21 اختبار pytest |
| `example.py` | مثال تشغيلي: جلسة من 6 خطوات |
| `README.md` | هذا الدليل (اندماج + دليل عمل) |

## النموذج الرياضي

```
P(صحيح | θ, a, b) = 1 / (1 + exp(-a(θ - b)))        a = التمييز، b = الصعوبة
I(θ)              = a² · P · (1 - P)                أقصاها a²/4 عند θ = b
score             = E[I(θ)]  حيث θ ~ N(θ̂, SE²)    تكامل عددي حتمي (trapezoid، ±4·SE)
SE المتوقع بعد البند ≈ 1 / sqrt(1/SE² + I(θ̂))
```

- ثابت القياس D = 1، مطابق للأصل (`prob_correct`/`fisher_information` في `irt_model.py`) حتى تبقى المعاملات قابلة للتبادل بين المحركين.
- عند `SE = 0` تنهار المعلومة المتوقعة إلى المعلومة النقطية تمامًا، أي قاعدة أقصى معلومة الكلاسيكية نفسها.
- فائدة SE: في أول الجلسة θ غير مؤكدة، والبند عالي التمييز قمته ضيقة؛ عند SE=1 يحتفظ بند a=3 مطابق لـ θ بنحو 46% فقط من معلومته القصوى في التوقع، مقابل نحو 83% لبند a=1. الترتيب بالتوقع يخصم هذه الهشاشة بدل معاملة θ̂ كحقيقة.
- كسر التعادل حتمي: الدرجة، ثم المعلومة النقطية، ثم |b − θ| الأصغر، ثم `item_id` أبجديًا. نفس المدخلات ⇒ نفس الاختيار دائمًا (إلا مع `top_k > 1` وبذرة ثابتة يبقى قابلًا لإعادة الإنتاج).

## الواجهة

```python
from irt_cat_selector import CATSelector, ItemCandidate, should_stop

selector = CATSelector(
    concept_targets={"algebra": 0.6, "geometry": 0.4},  # أوزان blueprint (تُطبَّع داخليًا)
    max_exposure_rate=0.25,  # سقف تعرض عبر الجلسات (اختياري)
    enemy_pairs=[("alg4", "geo4")],  # لا يجتمعان في جلسة (اختياري)
    top_k=1,  # >1 = randomesque بين الأوائل
    seed=42,  # بذرة إعادة الإنتاج
)

result = selector.select(
    theta=0.8,  # θ̂ الحالية من AbilityEstimator
    bank=items,  # ItemCandidate أو IRTItem أو dict (a/b أو discrimination/difficulty)
    se=0.55,  # الخطأ المعياري الحالي
    used_item_ids={"alg1"},  # المستبعد دائمًا
    concept_counts={"algebra": 1, "geometry": 0},  # اختياري: يُحسب من used إن غاب
    exposure_counts={"alg4": 40},
    total_sessions=100,  # لتفعيل سقف التعرض
)
# result: item, information, expected_information, p_correct,
#         expected_se_after, n_candidates, relaxations, explanation
# أو None إذا نفد البنك المؤهل.

ranked = selector.rank(theta, bank, se=se, used_item_ids=used)  # كل المؤهلين مرتبين
decision = should_stop(se, n_administered, target_se=0.30, min_items=5, max_items=20)
```

### القيود وترتيب إرخائها

1. **لا يُرخى أبدًا:** البنود المستخدمة، والبنود العدوة لبند مستخدم.
2. **حصة المفهوم:** لا يؤهل إلا مفهوم صاحب أكبر عجز عن حصته المستهدفة. إن كان مفهوم العجز بلا بنود متبقية، تُرخى الحصة ويُسجَّل `"concept_quota"` في `result.relaxations`.
3. **سقف التعرض:** بند ظهر في نسبة ≥ `max_exposure_rate` من الجلسات السابقة يُستبعد؛ إن أفرغ ذلك المجموعة يُرخى ويُسجَّل `"exposure_cap"`.
4. الإرخاء لا يحدث صامتًا أبدًا؛ يظهر في `relaxations` وفي نص `explanation`.

## دليل العمل (جلسة CAT كاملة)

1. **قبل الجلسة:** بنك بنود **معايَرة** (a, b لكل بند، من `ItemCalibrator` في الأصل أو معايرة خارجية) و`concept_id` لكل بند. بلا معايرة لا معنى للمعلومة؛ قيم a=1/b=0 الافتراضية للتجربة فقط.
2. **البدء:** θ̂ = 0 وSE = 1 (التوزيع القبلي)، أو θ̂ من جلسة سابقة مع SE أكبر قليلًا ليعكس النسيان بين الجلسات.
3. **كل خطوة:** `select()` ← اعرض البند ← سجّل الإجابة ← حدّث θ̂ وSE بـ `AbilityEstimator.estimate()` في الأصل ← أضف البند إلى `used_item_ids` وحدّث `concept_counts`.
4. **الإيقاف:** `should_stop()` — بلوغ SE المستهدف (افتراضي 0.30) بعد حد أدنى من البنود (افتراضي 5، حتى لا تخدع سلسلة حظ مبكرة)، أو بلوغ الحد الأقصى (افتراضي 20). نفاد البنك (`select` يعيد `None`) إيقاف أيضًا ويجب تسجيله كسبب.
5. **بعد الجلسة:** حدّث عدّادات التعرض العالمية (`exposure_counts` +1 لكل بند مُدار، و`total_sessions` +1) واحفظها؛ بدون حفظها عبر الجلسات لا يعمل سقف التعرض.
6. **الضبط:** `top_k=3..5` مع بذرة لكل جلسة يوزع التعرض على بنود شبه متكافئة بكلفة معلومة صغيرة؛ حصص المفاهيم من مخطط المنهج لا من حجم البنك؛ ارفع `target_se` (دقة أقل) لاختبارات قصيرة تكوينية واخفضه لقرارات إتقان.

مثال تشغيلي جاهز: `python3 example.py` (قيم θ/SE فيه توضيحية؛ في النظام الحقيقي تأتي من `AbilityEstimator`).

## الاندماج في CogitoLearn (عند الاعتماد، لا الآن)

الأصل لم يُمسّ. خطوات الدمج المقترحة في Service 4:

1. انسخ `irt_cat_selector.py` إلى `services/4_adaptive_pedagogy/irt_engine/cat_selector.py`.
2. صدّر `CATSelector, ItemCandidate, should_stop` من `irt_engine/__init__.py` ومن `services/4_adaptive_pedagogy/__init__.py` بجانب `AdaptiveItemSelector` (يبقى القديم كمسار احتياطي ومقارنة A/B).
3. في `pedagogy_coordinator.py` (حيث يُبنى `self.irt_selector` حاليًا عند السطرين 159–160) أضف:

   ```python
   self.cat_selector = CATSelector(
       concept_targets=blueprint,  # من إعدادات المنهج
       max_exposure_rate=0.25,
       enemy_pairs=enemy_pairs,  # من بيانات البنك إن وجدت
       top_k=3,
       seed=session_seed,
   )
   ```

4. حلقة الجلسة: لا تستخدم `run_adaptive_session` القديمة إن أردت مزايا الإضافة (هي تستدعي المختار القديم داخليًا)؛ اكتب الحلقة صراحة:

   ```python
   estimate = AbilityEstimate(0.0, 1.0, 0, 0.0)
   used, administered, responses = set(), [], []
   while True:
       result = coordinator.cat_selector.select(
           estimate.theta,
           item_bank,
           se=estimate.standard_error,
           used_item_ids=used,
           exposure_counts=exposure_counts,
           total_sessions=total_sessions,
       )
       if result is None:
           break  # نفد البنك
       answer = administer(result.item)  # عرض + إجابة الطالب
       used.add(result.item.item_id)
       administered.append(
           IRTItem(
               result.item.item_id,
               result.item.concept_id,
               result.item.discrimination,
               result.item.difficulty,
           )
       )
       responses.append(answer)
       estimate = coordinator.irt_estimator.estimate(administered, responses)
       if should_stop(estimate.standard_error, len(used)).stop:
           break
   ```

   بنود `IRTItem` الأصلية تُقبل مباشرة في `bank` (نفس أسماء الحقول) دون تحويل.
5. **التخزين:** عدّادات التعرض و`total_sessions` حالة عالمية عبر الطلاب؛ مكانها مخزن حالة الطلاب/البنك الحالي، وتُحدَّث مرة واحدة عند نهاية كل جلسة (لا عند كل اختيار، حتى لا تُحتسب جلسة ملغاة).
6. **الإعدادات:** أضف إلى `config.py` بجانب ثوابت `IRT_*` الحالية: `CAT_TARGET_SE=0.30`, `CAT_MIN_ITEMS=5`, `CAT_MAX_ITEMS=20`, `CAT_TOP_K=3`, `CAT_MAX_EXPOSURE_RATE=0.25`.
7. انقل الاختبارات إلى `services/4_adaptive_pedagogy/tests/test_cat_selector.py` وشغّل مجموعة Service 4 كاملة؛ المعيار: صفر فشل جديد.

## الاختبارات

```bash
cd integrated_additions/add12_irt_cat_selector
python -m pytest -q test_irt_cat_selector.py
python3 example.py
```

النتيجة عند التسليم: **21 passed** (Python 3.12). تغطي: رياضيات 2PL (قمة المعلومة a²/4، التماثل، الاستقرار عند الأطراف)، المعلومة المتوقعة (انهيارها عند SE=0 وخصم القمة الضيقة)، الاختيار المطابق لـ θ، الاستبعاد والنفاد، كسر التعادل الحتمي، قبول dict و`IRTItem`-like، حصة المفهوم وإرخاؤها المُبلَّغ، سقف التعرض وإرخاؤه، البنود العدوة (لا تُرخى)، randomesque بالبذرة، قاعدة الإيقاف، أخطاء التحقق، ومحاكاة جلسة مصغرة بلا تكرار تتدرج صعوبتها مع θ.

## الحدود بصراحة

- **2PL فقط:** لا معامل تخمين c (3PL) ولا حد أعلى d (4PL)؛ بنود اختيار من متعدد سهلة التخمين ستُبالغ معلومتها عند θ المنخفضة.
- المعاملات a/b مفترضة معايَرة ودقيقة؛ خطأ المعايرة لا يدخل في الدرجة، وSE المستخدم عدم يقين θ فقط.
- المعلومة المتوقعة تقريب بايزي عملي، ليست معيار KL/تباين خلفي متوقع كامل؛ قد لا يقلب الترتيب دائمًا عن المعلومة النقطية، بل يخصم القمم الضيقة نسبيًا.
- `expected_se_after` تقريب (معلومة فيشر عند θ̂)، لا SE فعلي بعد إجابة بعينها.
- حصص المفاهيم والبنود العدوة بيانات يجب أن يؤلفها صاحب المنهج؛ لا تُستنتج من البنك.
- لم يُتحقق على طلاب حقيقيين ولا على بنك CogitoLearn الفعلي؛ التحقق الحالي وحدات + محاكاة مصغرة حتمية. قبل أي ادعاء في الورقة: محاكاة طلاب اصطناعيين بـ θ معروفة تقارن RMSE وطول الاختبار بين هذا المختار و`AdaptiveItemSelector` الأصلي.
