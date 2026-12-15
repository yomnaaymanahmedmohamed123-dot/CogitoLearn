# add05 — Mastery-Aware RAG Reranking
# إعادة ترتيب نتائج الاسترجاع بحسب ضعف مفاهيم الطالب

إضافة مستقلة (standalone) لـ CogitoLearn: طبقة إعادة ترتيب تجلس بين استرجاع
Service 3 وبناء السياق، فترفع المقاطع التي تشرح مفاهيم الطالب ضعيف فيها
(حسب BKT من Service 4) وتخفّض نسبيًا ما أتقنه — دون أن تسمح أبدًا لمقطع
غير ذي صلة بالسؤال بأن يتقدّم لمجرد أنه يعالج نقطة ضعف.

**الأصل لم يُعدَّل**: لا تغيير في `simulator_impl/`؛ الاندماج أدناه مقترح
جاهز للتطبيق وقت ما يقرر الفريق، والموديول يعمل وحده الآن.

## الملفات

| الملف | الدور |
|---|---|
| `mastery_rerank.py` | الموديول كله (stdlib فقط، صفر تبعيات) |
| `__init__.py` | إعادة تصدير الواجهة العامة |
| `demo.py` | مثال تشغيل فوري: `python3 demo.py` |
| `tests/test_mastery_rerank.py` | 20 اختبار pytest |

## الفكرة والمعادلة

```
weakness(c)    = 1 - bkt_p_mastery(c)                  # من Service 4
chunk_weakness = max / mean لضعف مفاهيم المقطع
                 (+ ضعف المتطلبات السابقة × prereq_discount، اختياري)
base_score     = alpha × relevance + beta × chunk_weakness
الاختيار النهائي = MMR: base_score − diversity_lambda × تشابه المفاهيم مع المُختار
```

الافتراضيات: `alpha=0.70, beta=0.30, min_relevance=0.40, diversity_lambda=0.15`.

### ضمانات مدمجة

1. **أرضية الصلة**: مقطع درجته `< min_relevance` (نفس `min_score=0.40` في
   `RAGEngine`) يُستبعَد قبل أي رفع — الضعف لا ينقذ عدم الصلة.
2. **غياب بيانات الإتقان** (profile فارغ/None) ⇒ الترتيب الأصلي كما هو،
   فلا كسر عند تعذّر Service 4.
3. **تنوّع MMR**: لا تُملأ النافذة بثلاثة مقاطع عن نفس المفهوم الضعيف
   بينما مفهوم ضعيف آخر مهمل.
4. **حتمي وقابل للتفسير**: التعادل يُكسَر بالترتيب الأصلي، وكل نتيجة تحمل
   `breakdown()` وسببًا نصيًا (`promoted 1: teaches weak concept ...`).
5. **لا تعديل للمدخلات**: `rerank_points` يعيد نفس كائنات Qdrant بترتيب جديد.

## دليل العمل (تشغيل مستقل)

```bash
cd integrated_additions/add05_mastery_rerank
python3 demo.py            # مثال قبل/بعد
pytest -q tests/           # 20 اختبارًا
```

```python
from mastery_rerank import MasteryProfile, MasteryReranker, RerankConfig

profile = MasteryProfile.from_mapping({"recursion": 0.10, "loops": 0.95})
# أو من حالات Service 4 مباشرة:
# profile = MasteryProfile.from_student_states(store.get_student_profile(student_id))

reranker = MasteryReranker(RerankConfig(top_k=3))
results = reranker.rerank(points, profile)  # نتائج مفصّلة + تفسير
points = reranker.rerank_points(points, profile)  # نفس الكائنات، ترتيب جديد
```

المدخلات المقبولة: نقاط Qdrant (`.score` + `.payload`) كما يعيدها
`RAGEngine.retrieve`، أو dicts بنفس الشكل، أو `Candidate`.
معرّفات المفاهيم تُقرأ من `payload["concept_ids"]` أو `payload["concept_id"]`
أو `payload["extra_metadata"]["concept_ids"]`.
مفهوم غير معروف للطالب يُعامل بـ BKT prior ‏`0.15` (نفس افتراضي
`StudentConceptMastery`)، قابل للتغيير بـ `unknown_mastery`.

## الاندماج في Service 3 (مقترح — لم يُطبَّق على الأصل)

النقطة الصحيحة: داخل `RAGEngine.retrieve` بعد بحث Qdrant وقبل
`build_context`، مع **استرجاع أوسع ثم تضييق** (rerank يحتاج مرشحين أكثر
من العدد النهائي وإلا لا معنى لإعادة الترتيب):

```python
# services/3_router_and_verifier/rag_engine.py  (مقترح)
from mastery_rerank import MasteryProfile, MasteryReranker, RerankConfig


class RAGEngine:
    def __init__(
        self, memory_service=None, llm=None, min_score=0.40, student_state_store=None
    ):  # Service 4
        ...
        self.student_state_store = student_state_store
        self.reranker = MasteryReranker(RerankConfig(top_k=3, min_relevance=min_score))

    def retrieve(self, query, top_k=3, student_id=None):
        if not self.memory_service:
            return []
        q_emb = self.memory_service.embedder.encode_query(query)
        points = self.memory_service.qdrant.search(
            collection_name=self.memory_service.collection_name,
            query_vector=q_emb,
            limit=max(top_k * 4, 12),  # مرشحون أوسع
            score_threshold=self.min_score,
        )
        if student_id and self.student_state_store:
            profile = MasteryProfile.from_student_states(
                self.student_state_store.get_student_profile(student_id)
            )
            return self.reranker.rerank_points(points, profile)[:top_k]
        return points[:top_k]
```

ثم يُمرَّر `student_id` من `ask()`/`answer_question()` (Service 5 يعرفه أصلًا).
بدون `student_id` يبقى السلوك الحالي حرفيًا.

### متطلب بيانات واحد (Service 2)

المقاطع يجب أن تحمل مفاهيمها: `VectorPayload` الحالي لا فيه `concept_ids`،
لكن فيه `extra_metadata` — والموديول يقرأ منها أصلًا، فالاندماج لا يحتاج
تغيير schema: عند الفهرسة يُكتب
`extra_metadata={"concept_ids": [...]}` من ربط المقطع بمفاهيم PKG
(مستخرج المفاهيم في Service 2). مقطع بلا وسوم مفاهيم لا ينهار: يُرتَّب
بالصلة فقط ويُوثَّق ذلك في تفسيره.

اختياريًا: تمرير `prerequisites={concept: [prereqs]}` من حواف
`PREREQUISITE_OF` في PKG فيرفع أيضًا ما يعالج متطلبًا سابقًا ضعيفًا.

## ضبط الإعدادات

| الإعداد | الافتراضي | متى تغيّره |
|---|---|---|
| `alpha` / `beta` | 0.70 / 0.30 | ارفع `beta` لجلسات مراجعة/علاج ضعف، اخفضه لأسئلة امتحان دقيقة |
| `min_relevance` | 0.40 | طابِق `RAGEngine.min_score` دائمًا |
| `top_k` | None (الكل) | 3 للإجابة (كالحالي)، 6 للتلخيص |
| `aggregation` | `max` | `mean` لو المقاطع طويلة متعددة المفاهيم وتريد تخفيف أثر مفهوم واحد |
| `diversity_lambda` | 0.15 | 0 لإيقاف MMR؛ أعلى لتنوّع أكبر |
| `prereq_discount` | 0.5 | وزن ضعف المتطلب السابق مقابل المباشر |
| `normalize_relevance` | False | True فقط لو درجات المسترجِع ليست ~[0,1] (min-max يضخّم فروقًا صغيرة في مجموعات صغيرة) |

## كيف تتحقق أنه يفيد (تقييم مقترح)

- **Weak-concept coverage@k**: نسبة مفاهيم الطالب الضعيفة (mastery<0.4)
  الممثلة في أعلى k، قبل/بعد — يجب أن ترتفع.
- **Groundedness ثابت**: درجة تحقق NLI في Service 3 لا يجب أن تنخفض
  (الأرضية تحمي الصلة) — أي انخفاض يعني `beta` عاليًا أكثر من اللازم.
- **A/B على أسئلة حقيقية**: نفس الأسئلة بملفات إتقان مختلفة يجب أن تعطي
  سياقات مختلفة الترتيب وإجابات بنفس الدقة لكن بأمثلة أنسب للطالب.

## حدود معروفة

- جودة الرفع = جودة وسم المفاهيم على المقاطع؛ وسم خاطئ ⇒ رفع خاطئ
  (التفسير في `breakdown()` يجعل ذلك قابلًا للرصد).
- لا يغيّر *محتوى* الشرح ولا صعوبته — ذلك دور Service 4؛ هنا الترتيب فقط.
- BKT mastery لحظية؛ لا يستخدم FSRS/next_review_due (مرشح لتوسعة لاحقة:
  رفع ما حان وقت مراجعته).
