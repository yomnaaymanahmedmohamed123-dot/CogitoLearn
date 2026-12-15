# CogitoLearn — وصل الإضافات الـ15 وجسر الأفاتار (فعليًا)

الفرع: `feat/additions-avatar-bridge` (PR #2). هذا الوصل يحوّل الإضافات
من وحدات مستقلة مختبرة إلى مسارات حقيقية داخل المنسّق والراوتر.

## تقسيم الفريق الرسمي (NLP_Project_Deadlines-.pdf)

بداية 12 نوفمبر 2026، والهدف قبل المناقشة 1 ديسمبر 2026. قائد الفريق
غير مسمى في الملف.

| العضو | الدور | موضعه في هذا الوصل |
|---|---|---|
| يمنى أيمن | مهندسة ابتلاع متعدد الوسائط | Service 1 (لم يُلمس) + تكامل نهائي واختبار (خطة الهولوغرام) |
| محمد علاء | قواعد متجهات وPKG | add08 حارس التضمين 1024 + عرض الهولوغرام |
| محمد السيد | RAG وLLM | add05 إعادة الترتيب + add13 مدقق الاستشهادات في Service 3 |
| عمار عبد الفتاح | مهندس تربية تعليمية | add01/02/04/07/09/10/11/12/14 داخل المنسّق + ربط RAG (خطة الهولوغرام) |
| نور الدين | مهندس نظام وربط | مسارات FastAPI للجسر + محادثة صوتية (خطة الهولوغرام) |

## خطة الهولوغرام الرسمية

محمد: أفاتار ثلاثي VRM — **الشخصية الجاهزة مفضلة على التصميم من
الصفر** (حقل `character: {format: VRM, source: ready_made, asset}` في
حمولة الهولوغرام، يُضبط الأصل عبر `COGITOLEARN_AVATAR_VRM_ASSET` أو
معامل الطلب). محمد علاء: عرض الهولوغرام (هرم Pepper's-ghost، 4
اتجاهات). نور: محادثة صوتية (نص منطوق جاهز لـTTS في العقد). عمار:
ربط RAG بالجسر. يمنى: تكامل نهائي واختبار. أفاتار بصورة/صوت شخص
حقيقي يبقى متوقفًا على موافقة موثقة؛ الجسر يعمل مع شخصية عامة جاهزة
بنفس العقد دون تغيير.

## ما وُصل

- **العقد**: `AvatarDirective` وملحقاته (enums، `NormalisedBBox`،
  `VisualCue`) انتقلت حرفيًا إلى قسم جديد في `common/contracts.py`؛
  وحدة add03 تستوردها من هناك وتعيد تصديرها. دوال البناء عبر
  `services/4_adaptive_pedagogy/avatar_bridge.py`.
- **`last_review_at`**: حقل اختياري في `StudentConceptMastery` يختمه
  مجدولا FSRS الاثنان (`FSRSScheduler.schedule_review` و
  `FSRS5Scheduler.review_card`)؛ الأول يستخدمه لحساب الأيام المنقضية.
- **بُعد التضمين محسوم 1024**: `EMBEDDING_DIMENSION = 1024` في العقود،
  وحارس add08 في `services/2_memory_and_pkg/embedding_contract.py`
  يُتحقق منه عند إنشاء مجموعة Qdrant وقبل كل upsert، ومتجه الاستعلام
  في `RAGEngine.retrieve`. متجه 768 = نموذج خاطئ، لا حشو ولا قص.
- **المنسّق** (`PedagogyCoordinator`): add01 اضمحلال الإتقان قبل تحديث
  BKT وفي قراءات المراجعات المستحقة وخطط الجلسة؛ add02 بوابة MCQ
  fail-closed عند حقن محقّق Service 3 (تفعيلها في البوابة عبر
  `COGITOLEARN_ENFORCE_MCQ_GATE=1`) مع تسجيل الرفض في
  `mcq_gate_rejections`؛ add04 ثقة اختيارية في `process_mcq_response`
  وتقرير معايرة؛ add09 ترتيب/تخطيط المراجعات؛ وطرق مباشرة لـ
  add07/10/11/12/14. كل تغذية MCQ تحمل `avatar_directive`.
- **الراوتر** (`RAGEngine`): add05 إعادة ترتيب بملف إتقان اختياري،
  add13 بوابة استشهادات (لا استشهاد مخترع)، وحمولة أفاتار في الرد
  الموثّق — الامتناع الصريح عند غياب الدليل كما هو.
- **مسارا FastAPI** (`api_routes/avatar_router.py`، مضمّنان في
  `server.py`): `POST /pedagogy/avatar-directive/mcq-feedback` و
  `GET /pedagogy/avatar-directive/due-reviews/{student_id}`.
- **Service 5**: add06 خريطة المعلم الحرارية وadd15 الطالب الاصطناعي
  عبر `ui_additions.py`.

## الاختبارات

```bash
python -m pytest tests/test_additions_wiring.py -q        # 8 passed
# كل إضافة من مجلدها: المجموع 374 passed
python -m pytest services/4_adaptive_pedagogy/tests tests/unit/test_contracts.py -q  # 108 passed
```

ملحوظة: تشغيل اختبارات الإضافات من جذر المستودع دفعة واحدة يفشل في
بعضها بسبب افتراضات conftest للاستيراد بالاسم المجرد (سابق للوصل)؛
التشغيل الصحيح من مجلد كل إضافة كما في `ADDITIONS_MERGE_README.md`.
