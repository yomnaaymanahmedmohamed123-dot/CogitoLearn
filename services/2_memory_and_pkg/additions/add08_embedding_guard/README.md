# إضافة 08 — Embedding Dimension Guard (حارس بُعد التضمين)

حارس يرفض أي متجه تضمين بُعده غير **1024** قبل أن يصل إلى Qdrant، ويحوّل عطل
الانحدار التاريخي (768 مقابل 1024) من خطأ HTTP 500 غامض داخل Qdrant إلى خطأ
محلي فوري واضح يسمّي البُعد المتوقع والفعلي وموضع المتجه المخالف.

> هذه الإضافة ملفات جديدة فقط داخل `integrated_additions/add08_embedding_guard/`.
> لم يُعدَّل أي ملف أصلي في المشروع؛ الاندماج أدناه خطوات يدوية لاحقة.

---

## 1) العطل الذي تمنعه (انحدار 768)

- مجموعة Qdrant في Service 2 تُنشأ ببُعد ثابت 1024 (بُعد BGE-M3 الكثيف):
  `memory_service.py` يستدعي `ensure_collection(..., vector_size=1024)`،
  و`qdrant_manager.py` افتراضيه `vector_size=1024` أيضًا.
- في العطل الموثق كانت المتجهات الفعلية من المضمِّن بُعدها **768**، فلم يظهر
  التعارض إلا عند الإدخال (upsert) داخل Qdrant، ورجع رفع المحاضرة بخطأ
  **HTTP 500** دون رسالة تشرح السبب.
- الحارس يفحص البُعد محليًا قبل أي نداء لـQdrant، فيفشل الطلب فورًا برسالة مثل:

```text
Embedding dimension mismatch in points[0] (id=chunk-2): expected 1024
(BGE-M3 / Qdrant collection size), got 768. Refusing to send this vector
to Qdrant. Check that the embedder model matches the collection
configuration; do not pad or truncate the vector.
```

### تنبيه مهم قبل الاندماج — أيّ بُعد هو العقد عندك؟

الإصلاح الموثق للعطل الأصلي جعل بُعد المجموعة 768 ليناسب المضمِّن الفعلي وقتها،
بينما تصميم Service 2 في `simulator_impl` (BGE-M3) عقده 1024. الحارس افتراضيه
1024 كما هو مطلوب هنا، وهو **قابل للضبط من مكان واحد**
(`EmbeddingDimensionGuard(expected_dim=...)`). قبل التفعيل تأكد أن ثلاثة أشياء
متفقة على الرقم نفسه: نموذج التضمين، بُعد مجموعة Qdrant، وقيمة الحارس:

- إن كان المضمِّن BGE-M3 فعلًا → اترك الافتراضي 1024.
- إن كان نشرُك الحالي يعمل بمضمِّن 768 ومجموعة 768 → إما بدّل المضمِّن إلى
  BGE-M3 وأعد إنشاء المجموعة والفهرسة، أو أنشئ الحارس بـ`expected_dim=768`
  صراحة. تفعيل حارس 1024 فوق مضمِّن 768 سيرفض كل شيء — وهذا مقصود كإشارة
  فشل سريع (fail-fast) بدل فهرسة صامتة خاطئة، لكنه سيوقف الرفع حتى تُحسم
  المسألة، فلا تفعّله قبل حسمها.
- تغيير البُعد في أي اتجاه يعني مجموعة جديدة وإعادة فهرسة المحاضرات القديمة؛
  المتجهات القديمة لا تبقى صالحة.

## 2) الملفات

| الملف | الدور |
|---|---|
| `embedding_guard.py` | الوحدة نفسها — مكتبة قياسية فقط، بلا أي اعتماد خارجي (NumPy اختياري ويُقبل بالـduck-typing دون استيراده) |
| `__init__.py` | إعادة تصدير الواجهة العامة عند استعمالها كحزمة |
| `test_embedding_guard.py` | اختبارات pytest (43 حالة) ومنها اختبار انحدار 768 |
| `example_usage.py` | مثال تشغيلي بمدير Qdrant وهمي يثبت أن دفعة 768 لا تصل Qdrant |
| `pytest_output.txt` | مخرجات تشغيل الاختبارات الفعلي |
| `README.md` | هذا الدليل |

## 3) الواجهة (API)

| الدالة / الصنف | الاستعمال |
|---|---|
| `EXPECTED_EMBEDDING_DIM = 1024` | الثابت المرجعي لبُعد BGE-M3 |
| `validate_embedding(vector, *, expected_dim=1024, context="embedding")` | متجه واحد: قائمة/tuple مسطحة أو مصفوفة NumPy أحادية البُعد؛ يرجع المتجه كما هو أو يرفع `EmbeddingDimensionError` |
| `validate_embeddings(vectors, ...)` | دفعة كاملة ذرّيًا (قائمة متجهات أو مصفوفة `(n, 1024)`)؛ أول متجه مخالف يرفع مع رقمه مثل `embeddings[2]` |
| `validate_query_vector(vector, ...)` | متجه بحث/استعلام بنفس العقد |
| `validate_points(points, ...)` | نقاط Qdrant (`PointStruct`-like): يفحص `.vector` المسطح أو قاموس المتجهات المسماة `{"dense": [...]}`، ويضمّن `id` النقطة في الرسالة |
| `validate_collection_vector_size(vector_size, ...)` | فحص إقلاع: بُعد المجموعة المعلن يطابق الحارس |
| `EmbeddingDimensionGuard(expected_dim=1024)` | حارس مربوط ببُعد واحد: `validate` / `validate_batch` / `validate_query` / `validate_points` / `check_collection` / `guarded_upsert(manager, collection, points)` / `guarded_search(manager, collection, query, **kw)` |
| `EmbeddingDimensionError` | استثناء (`ValueError`) بخصائص `expected` و`actual` و`context` |

قواعد صارمة مقصودة:

- **لا إصلاح صامت أبدًا**: لا حشو بالأصفار لمتجه 768 ولا اقتطاع لمتجه أطول؛
  ذلك يفسد فضاء التضمين دلاليًا. التعارض خطأ إعداد/نموذج ويُصلح من مصدره.
- **ذرّية الدفعة**: تُفحص كل النقاط قبل أي upsert، فلا تُفهرس محاضرة نصف
  فهرسة بسبب مقطع واحد مخالف؛ و`guarded_upsert` لا ينادي Qdrant إطلاقًا عند
  الرفض (مثبت باختبار ومدير وهمي).
- يرفض أيضًا ما كان سيفشل داخل Qdrant أو يفسد البحث بصمت: متجه فارغ/متداخل،
  نص/عدد مفرد/`None`، مصفوفة `(1, 1024)` ثنائية البُعد، عناصر غير رقمية أو
  `bool`، وقيم `NaN`/`inf`.

## 4) الاندماج في Service 2 (خطوات يدوية — لم تُنفَّذ هنا)

المكان المقترح للنسخ:
`services/2_memory_and_pkg/embeddings/embedding_guard.py`
(بجوار `bge_m3_embedder.py`)، والاختبار إلى مجلد اختبارات الخدمة.

### أ) في `memory_service.py` — الفحص الأهم، بعد التضمين وقبل بناء النقاط

```python
from .embeddings.embedding_guard import EmbeddingDimensionGuard

# في __init__ بعد ensure_collection:
self.guard = EmbeddingDimensionGuard()  # 1024 = BGE-M3
self.guard.check_collection(1024)  # يفشل عند الإقلاع لا عند أول رفع

# في process_and_index_text بعد encode مباشرة:
embeddings = self.embedder.encode(chunks, normalize_embeddings=True)
self.guard.validate_batch(embeddings, context="embeddings")  # <-- جديد
```

وعند الإدخال استبدل النداء المباشر بالمحروس (دفاع ثانٍ على حدود Qdrant):

```python
self.guard.guarded_upsert(self.qdrant, self.collection_name, points)
# بدل: self.qdrant.upsert_points(self.collection_name, points)
```

### ب) في `qdrant_manager.py` — دفاع في العمق (اختياري لكن موصى به)

داخل `upsert_points` قبل `self.client.upsert(...)`:
`validate_points(points)`، وداخل `search` قبل `query_points`:
`validate_query_vector(query_vector)`. هكذا أي مستدعٍ مستقبلي يتجاوز
`MemoryService` يظل محميًا.

### ج) في `bge_m3_embedder.py` — عند المصدر (اختياري)

في `encode_query` مرّر الناتج على `validate_query_vector(...)` قبل إرجاعه،
فتُكتشف تبديلة نموذج خاطئة عند أول استعلام لا عند أول فهرسة.

### د) ترجمة الخطأ في طبقة HTTP

`EmbeddingDimensionError` خطأ إعداد خادم لا خطأ مستخدم: سجّله كاملًا في
السجل (فيه المتوقع/الفعلي/الموضع) وأعد للعميل رسالة عامة بحالة 500، ولا
تسرّب تفاصيل الإعداد. لا تحوّله إلى 422 إلا إن كان المتجه قادمًا من العميل
نفسه في واجهة ما.

## 5) دليل العمل (تشغيل وتحقق)

```bash
cd integrated_additions/add08_embedding_guard
python3 example_usage.py          # مثال: 1024 يمر، 768 يُرفض قبل Qdrant
pip install pytest                # numpy اختياري: بدونه تُتخطى حالاته فقط
python3 -m pytest test_embedding_guard.py -v
```

النتيجة الفعلية عند التسليم: **43 passed** (انظر `pytest_output.txt`)،
والمثال يطبع أن نداءات upsert الواصلة Qdrant = 1 (الدفعة السليمة فقط).

قائمة تحقق قبل الدمج في أي فرع:

1. حسم عقد البُعد (قسم التنبيه أعلاه) وتوثيقه في إعدادات الخدمة.
2. نسخ الوحدة + الاختبار، وتشغيل pytest داخل بيئة الخدمة.
3. إضافة النداءات الثلاثة (أ) على الأقل، و(ب) إن أمكن.
4. رفع محاضرة حقيقية واحدة: يجب أن يرجع 200 وتظهر في الاسترجاع.
5. اختبار سلبي يدوي مرة واحدة: بدّل المضمِّن مؤقتًا لنموذج 768 (أو مرّر
   متجه 768 في اختبار) وتأكد أن الرفض محلي بالرسالة الواضحة وأنه لم تُكتب
   أي نقطة في المجموعة.
6. التراجع عند الحاجة: حذف نداءات الحارس فقط يعيد السلوك السابق؛ لا بيانات
   ولا مخطط مجموعة يتغير بسبب الحارس نفسه.

## 6) استكشاف الأخطاء

| الرسالة / العرض | المعنى والتصرف |
|---|---|
| `got 768` | المضمِّن الحالي ليس BGE-M3 (أو إعداد نموذج خاطئ). بدّل النموذج أو اضبط عقد 768 كاملًا كما في التنبيه؛ لا تحشُ المتجه |
| `got 384` | غالبًا نموذج صغير (مثل MiniLM) تسلل للإعدادات؛ راجع اسم النموذج في `BGEM3Embedder` |
| `array shape is (1, 1024)` | ناتج `encode` لم يُفرد؛ خذ `[0]` أو `flatten` عند المضمِّن لا عند الحارس |
| `element [i] is not finite` | `NaN/inf` من النموذج أو من نص تالف؛ افحص المقطع المذكور في `context` |
| كل شيء يُرفض بعد التفعيل | عقد البُعد غير محسوم (حارس 1024 فوق مضمِّن/مجموعة 768) — ارجع لقسم التنبيه |
| `expected_dim must be a positive int` | قيمة إعداد خاطئة عند إنشاء الحارس؛ صحّحها لمصدر واحد |

## 7) حدود الإضافة

- تفحص البُعد والسلامة الرقمية فقط؛ لا تتحقق من جودة التضمين دلاليًا ولا من
  أن النموذج هو BGE-M3 فعلًا إن أنتج نموذج آخر 1024 بُعدًا — ذاك يحتاج فحص
  هوية نموذج/بصمة عند الإقلاع (إضافة لاحقة محتملة).
- لا تنشئ المجموعة ولا تعيد الفهرسة؛ تبقى مسؤولية `QdrantManager` والمشغّل.
- كلفة الفحص خطية في حجم الدفعة (1024 رقمًا لكل متجه) ومهملة قياسًا بكلفة
  التضمين والشبكة.
