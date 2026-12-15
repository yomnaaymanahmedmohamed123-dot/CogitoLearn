# add01 — Forgetting-Aware BKT × FSRS

إتقان BKT الحالي لا يتحرك إلا عند الإجابة؛ بين الجلسات يبقى مجمّدًا رغم أن قابلية الاسترجاع FSRS تتناقص.
هذه الإضافة تُضعف الإتقان المخزّن بقابلية الاسترجاع قبل تحديث BKT التالي أو عند أي قراءة للإتقان.

## النموذج

```
R(t, S) = (1 + (19/81) * t / S) ** -0.5        # FSRS-5, نفس منحنى fsrs5_optimizer.py
p_eff   = p_floor + (p_mastery - p_floor) * R ** kappa
```

- `p_floor` افتراضيًا 0.15 (نفس أولوية BKT ‏P(L0)): الإتقان يتناقص نحوها ولا ينزل تحتها، ولا يرتفع أبدًا بسبب النسيان.
- `kappa` في [0, 1]: صفر يعطّل الإضافة، وواحد يطبّق خصم R كاملًا.
- خيار `curve="fsrs45"` يستخدم منحنى المشروع v1 في `memory_optimizer.py`: ‏`R = (1 + t/(9S))^-1`.
- القيم الافتراضية غير مُعايَرة على بيانات حقيقية؛ معايرة `kappa`/`p_floor` على سجلات إجابات خطوة لاحقة، ولا تُدّعى هنا أي نتيجة تعليمية.

## الملفات

- `forgetting_bkt.py` — عقود Pydantic v2 بنفس أسلوب `common/contracts.py` (وfallback إلى dataclasses مُتحقَّقة عند غياب pydantic، أو بـ `COGITOLEARN_FORCE_DATACLASSES=1`)، ودوال: `retrievability`، `effective_mastery`، `decay_state`، `days_between`، `predict_correct_probability`.
- `test_forgetting_bkt.py` — 13 اختبار pytest.

`decay_state` لا يعدّل الحالة الأصلية ولا يمس حقول `fsrs_*`؛ يغيّر `bkt_p_mastery` فقط ويعيد سجل تدقيق `ForgettingDecayResult`.

## حقول fsrs

| الحقل | الدور هنا |
|---|---|
| `fsrs_stability` | ‏S بالأيام، مدخل منحنى R الأساسي |
| `fsrs_difficulty` | لا يدخل R مباشرة؛ أثره مدمج أصلًا في نمو S داخل المجدوِل |
| `next_review_due` | تاريخ استحقاق، **ليس** وقت آخر مراجعة — لا يصلح لقياس الفجوة |
| `last_review_at` | **غير موجود في العقد الحالي** ويجب إضافته: `Optional[str] = None` في `StudentConceptMastery`، ويُختم في `FSRSScheduler.schedule_review` و`FSRS5Scheduler.review_card` |

حتى يُضاف `last_review_at` يكون `days_between(None) = 0` فلا يحدث أي إضعاف (تعطيل آمن، لا أرقام مخترعة من تاريخ الاستحقاق).

## الاندماج في pedagogy_coordinator.py

بدون تعديل أي ملف أصلي في هذه الإضافة؛ خطوات الدمج المقترحة:

1. في `__init__`: ‏`self.forgetting = ForgettingBKTConfig()`.
2. في `process_mcq_response` (الخطوة 3) و`process_essay_response`، قبل `self.bkt.update_mastery`:

```python
gap_days = days_between(state.last_review_at)
state, decay = decay_state(state, gap_days, self.forgetting)
prev_mastery = state.bkt_p_mastery
```

ثم بعد `schedule_review` يُختم `last_review_at` بوقت الآن على الحالة المحفوظة.

3. في القراءات فقط (`get_student_mastery`، لوحة الطالب، `mastery_map` في `plan_next_session`): استخدم `effective_mastery(state, gap)` **دون حفظ** النتيجة.
4. حارس الإضعاف المزدوج: طبّق الإضعاف مرة واحدة لكل فجوة — إما حفظ الحالة المُضعفة مع ختم `last_review_at` عند الإجابة، أو حساب فعّال عند القراءة دون حفظ. الخلط بينهما يُضعف مرتين.
5. لا حاجة لمحوّل أنواع: الدوال تقرأ الحقول بالاسم و`decay_state` يستخدم `model_copy`، فيمرَّر `StudentConceptMastery` مباشرة بعد إضافة `last_review_at` للعقد.

## دليل العمل (تشغيل فعلي)

بيئة النظام بلا pydantic/pytest، فثُبّتا في `/tmp/add01_pkgs` (وهما أصلًا في `requirements.txt`): pydantic 2.14.4، pytest 9.2.0، Python 3.12.3.

```
$ PYTHONPATH=/tmp/add01_pkgs python3 -m pytest test_forgetting_bkt.py -v
collected 13 items
test_retrievability_matches_fsrs5_formula PASSED
test_retrievability_fsrs45_option_matches_project_v1 PASSED
test_zero_gap_no_decay PASSED
test_decay_formula_and_classification_drop PASSED
test_decay_monotonic_and_bounded_by_floor PASSED
test_higher_stability_decays_less PASSED
test_mastery_below_floor_never_rises PASSED
test_kappa_zero_disables_and_partial_kappa_softens PASSED
test_decay_state_immutable_and_fsrs_fields_untouched PASSED
test_predict_correct_drops_after_gap PASSED
test_days_between PASSED
test_validation_rejects_bad_inputs PASSED
test_dataclass_fallback_path PASSED
============================== 13 passed in 2.24s ==============================
```

مثال محسوب فعليًا من نفس التشغيل (p=0.96، ‏S=10 أيام، إعدادات افتراضية):

| الفجوة (يوم) | R | p_eff | التصنيف |
|---|---|---|---|
| 0 | 1.0 | 0.96 | MASTERED |
| 10 | 0.9 | 0.879 | LEARNING |
| 30 | 0.766131 | 0.7706 | LEARNING |
| 90 | 0.566947 | 0.6092 | LEARNING |

ملاحظة صدق: أول تشغيل فشل فيه اختبار واحد بسبب سماحية خاطئة في الاختبار نفسه (توقّع 0.15±0.01 عند فجوة 100 سنة والقيمة الصحيحة بالصيغة 0.178)؛ صُحّح الاختبار ليعيد حساب الصيغة، لا الكود.
