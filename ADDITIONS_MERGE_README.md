# CogitoLearn — حزمة دمج الإضافات وجسر الأفاتار

حزمة ملفات جديدة فقط: لا ملف أصلي في المستودع يُعدَّل أو يُستبدل بها.
كل إضافة مجلد مستقل (وحدة + اختبارات + README خاص بها فيه خطوات وصلها
التفصيلية)، وُضعت تحت خدمتها المقصودة في مجلد `additions/` جديد.
الأساس: برانش `fix/ingestion-500` (كوميت `406ac2d`).

## خريطة المواضع (أي ملف يذهب أين)

| الإضافة | الموضع في المستودع | الاختبارات |
|---|---|---|
| add01 forgetting_bkt | `services/4_adaptive_pedagogy/additions/add01_forgetting_bkt/` | 13 |
| add02 mcq_gate | `services/4_adaptive_pedagogy/additions/add02_mcq_gate/` | 15 |
| add03 avatar_directive (الجسر + `hologram_player.html`) | `services/4_adaptive_pedagogy/additions/add03_avatar_directive/` | 37 |
| add04 confidence_calibration | `services/4_adaptive_pedagogy/additions/add04_confidence_calibration/` | 25 |
| add07 misconception_clustering | `services/4_adaptive_pedagogy/additions/add07_misconception_clustering/` | 19 |
| add09 due_review_planner | `services/4_adaptive_pedagogy/additions/add09_due_review_planner/` | 19 |
| add10 prereq_path | `services/4_adaptive_pedagogy/additions/add10_prereq_path/` | 25 |
| add11 item_analysis | `services/4_adaptive_pedagogy/additions/add11_item_analysis/` | 29 |
| add12 irt_cat_selector | `services/4_adaptive_pedagogy/additions/add12_irt_cat_selector/` | 21 |
| add14 session_report | `services/4_adaptive_pedagogy/additions/add14_session_report/` | 11 |
| pedagogy_features (مخطط أسئلة متكيف + كاشف مفاهيم من نص حر + باني جلسة مراجعة) | `services/4_adaptive_pedagogy/additions/pedagogy_features/` | 37 |
| add05 mastery_rerank | `services/3_router_and_verifier/additions/add05_mastery_rerank/` | 20 |
| add13 citation_checker | `services/3_router_and_verifier/additions/add13_citation_checker/` | 26 |
| add08 embedding_guard | `services/2_memory_and_pkg/additions/add08_embedding_guard/` | 43 |
| add06 teacher_heatmap | `services/5_ui_and_eval_harness/additions/add06_teacher_heatmap/` | 23 |
| add15 synthetic_learner | `services/5_ui_and_eval_harness/additions/add15_synthetic_learner/` | 11 |
| هذا الملف | `ADDITIONS_MERGE_README.md` (جذر المستودع) | — |

المجموع: 374 اختبارًا (366 أصلية + 8 اختبارات مشغّل الهولوغرام). التعديل الوحيد على كود الإضافات عند التجهيز:
`pedagogy_features/_bootstrap.py` صار يستنتج جذر المستودع بالصعود من
موضعه الجديد (يبقى تجاوز `COGITOLEARN_V2_ROOT` يعمل). لا تغيير سلوك.

## التحقق

```bash
# من جذر المستودع بعد الدمج (يلزم pydantic؛ الباقي stdlib)
python3 -m pytest services/2_memory_and_pkg/additions \
  services/3_router_and_verifier/additions \
  services/4_adaptive_pedagogy/additions \
  services/5_ui_and_eval_harness/additions -q
# المتوقع: 374 passed (في بيئة بلا numpy: 370 passed + 4 skipped في add08)
```

اختبارات `pedagogy_features` تستورد محركات Service 4 الأصلية وعقود
`common/contracts.py` فعليًا (منها 3 اختبارات تكامل مع
`PedagogyCoordinator`)، فنجاحها دليل وصل لا عزل.

## خطوات الوصل بعد الدمج (قرارات لاحقة، ليست في هذه الحزمة)

الحزمة تضيف الوحدات مختبرة دون لمس أي ملف أصلي. الوصل الفعلي داخل
المنسّق/الراوتر خطوات منفصلة موثقة في README كل إضافة، وأهمها:

### عقود `common/contracts.py` التي تُلمس عند الوصل

1. **add03 (الجسر):** نقل الـenums و`NormalisedBBox` و`VisualCue`
   و`AvatarDirective` حرفيًا من `avatar_directive.py` إلى قسم جديد
   «Avatar Directive Contracts» في `common/contracts.py` (لا تعارض
   أسماء؛ `NormalisedBBox` منفصل عن `BoundingBox` لأن إحداثياته
   مُطبَّعة ومفحوصة). دوال البناء تبقى في وحدة خدمة
   (`services/4_adaptive_pedagogy/avatar_bridge.py` مقترحًا) تستورد
   العقد من `common.contracts`.
2. **add01 + add09:** إضافة حقل اختياري واحد إلى `StudentConceptMastery`:
   `last_review_at: Optional[str] = None`، يُختم في
   `FSRSScheduler.schedule_review` و`FSRS5Scheduler.review_card`.
   بدونه تعمل الإضافتان بتقدير مُعلَّم في `reasons`.
3. بقية الإضافات لا تحتاج أي تعديل عقد: تقرأ الحقول الحالية بالاسم
   (`bkt_p_mastery`، `fsrs_stability`، `next_review_due`،
   `grounding_span_ids`…) وتعيد عقودًا قائمة (`MCQQuestion` إلخ).

### مسارات FastAPI (Service 5) عند وصل الجسر

لا يوجد `pedagogy_router.py` في النسخة المفحوصة؛ المسارات المقترحة
(الكود الكامل في README add03):

- `POST /pedagogy/avatar-directive/mcq-feedback` ← `AvatarDirective`
  من `ResponseFeedback` (+ `MCQQuestion` اختياريًا).
- `GET /pedagogy/avatar-directive/due-reviews/{student_id}` ← حمولة
  الهولوغرام `to_hologram_payload(...)` التي يستهلكها
  `hologram_player.html` (يُنقل عندها إلى أصول Service 5 الثابتة).
- نفس النمط على `/rag/chat`: تمرير `VerifiedResponse` إلى
  `from_verified_response` فيحصل العميل على شرح مؤرّض أو امتناع صريح.

### نقاط وصل بقية الإضافات (ملخص؛ التفصيل في README كل واحدة)

- add01: داخل `PedagogyCoordinator` — إضعاف `bkt_p_mastery` بقابلية
  استرجاع FSRS قبل `get_due_reviews` و`plan_next_session`.
- add02: في `PedagogyCoordinator.generate_assessment` بعد توليد MCQ
  وقبل تقديمه، بمحقّق Service 3 (`nli_verifier`) بنفس التوقيع؛
  الرفض = إعادة توليد (fail-closed).
- add04: سؤال ثقة قبل كشف الإجابة؛ المعاملان يُطبَّقان على
  `p_slip`/`p_guess` بنفس أسماء حقول العقد.
- add05: إعادة ترتيب نتائج RAG في `services/3_router_and_verifier/rag_engine.py` (مقترح).
- add06: تبويب Streamlit يستورد `render_teacher_heatmap()`.
- add07: عنقدة الإجابات الخاطئة بتضمين BGE-M3 لاقتراح أنماط جديدة
  لمكتبة المفاهيم الخاطئة. عتبة TF-IDF عربي: ابدأ 0.25–0.45.
- add08: **قبل الوصل احسم عقد البُعد**: BGE-M3 = 1024؛ أي مضمّن
  يعطي 768 يعني نموذجًا خاطئًا — لا تحشُ المتجه (قائمة تحقق في README).
- add10: تفويض `topological_order()` في مخطّط مسار التعلم الحالي
  مع الحفاظ على عقده، و`CycleError` يرث `ValueError`.
- add11: طريقة اختيارية في `PedagogyCoordinator` لتحليل البنود.
- add12: تصدير `CATSelector, ItemCandidate, should_stop` من
  `irt_engine/__init__.py` ومن `services/4_adaptive_pedagogy/__init__.py`
  بجانب `AdaptiveItemSelector` (يبقى القديم احتياطيًا ومقارنة A/B)،
  وبناء `cat_selector` بجانب `irt_selector` في المنسّق.
- add13: في Service 3؛ ملحوظة أن مسار `summarize_all` الحالي يتخطى
  التحقق — مرّره على `check_claims`.
- add14: تجميع تغذيات الجلسة من المنسّق في تقرير عربي حتمي.
- add15: قياس/benchmark مستقل يقود `PedagogyCoordinator` بطلاب
  اصطناعيين؛ يصلح أساس نتائج الورقة وAblation لكل إضافة.
- pedagogy_features: تعمل فوق محركات Service 4 الحالية كما هي
  (مثبت باختبارات التكامل)؛ الوصل = استدعاؤها من المنسّق/الراوتر.

### تنبيهات

- Python 3.11+ فعليًا (صياغة `X | None` وتحليل `Z` في
  `fromisoformat`)؛ المشروع على 3.12.
- الأفاتار بصورة/صوت شخص حقيقي متوقف على موافقة موثقة؛ الجسر يعمل
  مع أفاتار عام بنفس العقد دون تغيير.
- لا أسرار في الحزمة، ولا ملفات بيانات طلاب، ولا `__pycache__`.
