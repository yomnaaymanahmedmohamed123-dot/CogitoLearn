# add10 — Prerequisite Learning Path (ترتيب طبولوجي مع كشف دورات)

إضافة مستقلة لـ CogitoLearn: وحدة `prereq_path.py` (stdlib فقط، بدون أي
اعتماديات) تبني مسار تعلّم من حوافّ `PREREQUISITE_OF` في الـ PKG، مع كشف
الدورات وتحديدها بعينها واقتراح إصلاحها. **لا تعدّل أي ملف في الأصل**
(`simulator_impl/`) — الاندماج اختياري وموصوف بالأسفل كخطوات يدوية.

## لماذا؟ الفجوة في الأصل

`services/4_adaptive_pedagogy/learning_path/path_planner.py` فيه ترتيب
طبولوجي (Kahn) يعمل، لكن عند وجود دورة — وهو وارد فعلًا لأن الحوافّ
مستخرَجة آليًا في `services/2_memory_and_pkg/knowledge_graph/prerequisite_miner.py`
— يرفع فقط:

```python
raise ValueError("Prerequisite graph contains a cycle")
```

بدون أي معلومة عن: أي مفاهيم تكوّن الدورة؟ أي حافة هي الأضعف/الأرجح خطأً؟
وما أقصر مسار لمفهوم هدف واحد؟ كما أن الحوافّ ذات الطرف غير المعروف تُتجاهل
صامتًا، وترتيب كسر التعادل غير حتمي بعد الجولة الأولى (`queue.pop(0)` +
إلحاق غير مرتّب). هذه الإضافة تسدّ الفجوات الأربع.

## الملفات

| الملف | الوصف |
|---|---|
| `prereq_path.py` | الوحدة: `PrerequisiteGraph`, `CycleError`, `Cycle`, `Edge`, `LearningPath`, `ValidationReport` |
| `test_prereq_path.py` | 25 اختبار pytest |
| `example.py` | مثال تشغيل فعلي (حوافّ NLP + دورة ضعيفة + مسار هدف) |
| `README.md` | هذا الملف: الاندماج + دليل العمل |

## واجهة الاستخدام

اتجاه الحافة كما في الأصل: `src -> dst` يعني «src متطلب سابق لـ dst»
فيُدرَس قبله.

```python
from prereq_path import PrerequisiteGraph, CycleError

g = PrerequisiteGraph.from_edges(
    [
        ("tokenization", "stemming", 0.95),  # (متطلب, مفهوم, ثقة الاستخراج)
        ("bag_of_words", "tf_idf", 0.95),
    ]
)
# أو مباشرة من كائنات الأصل دون استيرادها (duck-typing):
# g = PrerequisiteGraph.from_pkg(pkg_concepts, pkg_edges)

g.find_cycles()  # [Cycle(path=(...closed...), edges=(...)), ...]
g.is_acyclic()  # bool
g.suggest_cycle_repairs()  # أضعف حوافّ تُحذف حتى يصبح DAG (لا يعدّل الرسم)
g.topological_order()  # Kahn بـ heap: حتمي، ويقبل priority={id: float}
g.levels()  # موجات متوازية (أطول سلسلة متطلبات)
g.ancestors("tf_idf")  # كل المتطلبات المتعدّية
g.descendants("tokenization")
g.ready_frontier(mastered={"tokenization"})  # المفتوح الآن
g.learning_path("tf_idf", mastery_map={...}, mastery_gate=0.65)
#   -> LearningPath(steps, already_mastered, waves): أسلاف الهدف غير
#      المتقَنين + الهدف فقط، بترتيب طبولوجي؛ دورة في فرع آخر لا تعطّله
g.validate(known_concepts=[...])  # self-loops / duplicates / أطراف مجهولة
```

نقاط تصميم مهمة:

- **`CycleError` يرث من `ValueError`** — عقد الأصل (`except ValueError`)
  يظل يعمل، لكن الرسالة الآن تسمّي الدورة: `a -> b -> c -> a`، و`.cycles`
  تحمل المسارات والحوافّ برمجيًا.
- **كشف الدورات بـ Tarjan SCC تكراري** (بدون recursion) — سلسلة 5000 مفهوم
  مختبرة؛ دورة واحدة ملموسة لكل مكوّن قوي الترابط + كل self-loop.
- **إصلاح الدورات heuristic جشع** (feedback-arc): حذف الحافة الأقل ثقة
  داخل دورة وتكرار — مناسب لأن `entailment_conf` في `PKGEdge` يعبّر أصلًا
  عن ثقة الاستخراج؛ الاقتراح للمراجعة، لا يُطبَّق تلقائيًا أبدًا.
- **`priority` في الترتيب**: مرّر إتقان BKT فيُقدَّم الأضعف بين الجاهزين —
  يندمج طبيعيًا مع `mastery_map` في المخطّط الأصلي.

## الاندماج في `learning_path` الأصلي (يدوي، غير مطبَّق)

الهدف: إبقاء `LearningPathPlanner` كما هو سلوكيًا، مع رسائل دورة مفهومة
ومسار هدف. ثلاث خطوات صغيرة داخل
`simulator_impl/services/4_adaptive_pedagogy/`:

1. انسخ `prereq_path.py` إلى `learning_path/prereq_path.py` وصدّره من
   `learning_path/__init__.py` بجانب `LearningPathPlanner`.
2. في `LearningPathPlanner.__init__` بعد بناء `prereqs_of`، ابنِ الرسم
   وتحقق مبكرًا بدل اكتشاف الدورة عند أول تخطيط جلسة:

   ```python
   from learning_path.prereq_path import PrerequisiteGraph

   self.graph = PrerequisiteGraph.from_pkg(concepts, edges)
   report = self.graph.validate(known_concepts=self.concepts)
   if not report.ok:
       logger.warning("PKG prerequisite issues: %s", report)
   cycles = self.graph.find_cycles()
   if cycles:
       logger.warning(
           "prerequisite cycles %s; suggested repairs %s",
           [str(c) for c in cycles],
           self.graph.suggest_cycle_repairs(),
       )
   ```

3. استبدل جسم `topological_order()` بتفويض يحافظ على العقد الحالي
   (`ValueError` عند الدورة، لأن `CycleError` يرث منه):

   ```python
   def topological_order(self):
       return self.graph.topological_order()
   ```

   واختياريًا أضف مسار الهدف فوق `plan_session` الحالي:

   ```python
   def plan_to_target(self, target_id, mastery_map, theta=None):
       return self.graph.learning_path(
           target_id,
           mastery_map=mastery_map,
           mastery_gate=self.effective_gate(theta),
           priority=mastery_map,  # الأضعف إتقانًا أولًا بين الجاهزين
       )
   ```

اختبارات الأصل `tests/test_learning_path.py` تظل صالحة كما هي: ترتيب
المتطلبات محفوظ، والدورة ما زالت ترفع `ValueError` (الآن `CycleError`).

## دليل العمل

```bash
cd integrated_additions/add10_prereq_path
python3 example.py                       # عرض فعلي: دورة -> إصلاح -> مسار
python3 -m pytest -q test_prereq_path.py # 25 اختبارًا
```

ملحوظة بيئة: `pytest` غير مثبّت في بيئة العمل الحالية و`/tmp` ممتلئ،
فشُغّلت الاختبارات بتثبيت مؤقت خارج المشروع:

```bash
TMPDIR=/var/tmp python3 -m pip install --no-cache-dir --target /var/tmp/add10_pylibs pytest
TMPDIR=/var/tmp PYTHONPATH=/var/tmp/add10_pylibs python3 -m pytest -q -p no:cacheprovider test_prereq_path.py
# 25 passed in 0.38s
```

الوحدة نفسها لا تحتاج pytest ولا أي حزمة — `example.py` يعمل بـ python3 وحده.

### ما تغطّيه الاختبارات (25)

- ترتيب طبولوجي يحترم كل حافة، حتمي، ويستجيب لـ `priority`؛ موجات
  متوازية (diamond)؛ رسم فارغ/مفهوم واحد.
- دورة مسمّاة بمسار مغلق، self-loop، دورتان منفصلتان، `CycleError`
  كوريث `ValueError`، إصلاح بحذف الأضعف ثقة دون تعديل الرسم، ولا اقتراح
  على DAG سليم.
- مسار هدف أدنى ومرتّب، تخطّي المتقَن (مجموعة أو `mastery_map`+بوابة)،
  هدف متقَن = مسار فارغ، هدف مجهول = `KeyError`، ودورة في فرع آخر لا
  تعطّل المسار.
- أسلاف/أحفاد/جبهة جاهزة، تحقق بنيوي (تكرار/self-loop/طرف مجهول)،
  `strict=True`، دمج الحافة المكررة بالأعلى ثقة، محوّل `from_pkg`
  (تجاهل العلاقات غير `PREREQUISITE_OF`)، وسلسلة 5000 مفهوم بلا حدّ recursion.

### حدود معروفة

- إصلاح الدورات heuristic جشع، ليس feedback-arc-set أمثل (مسألة NP-hard) —
  كافٍ عمليًا لحوافّ مستخرَجة بثقة، والقرار النهائي للمراجعة البشرية.
- `find_cycles` يعيد دورة ملموسة واحدة لكل SCC، لا كل الدورات البسيطة
  (قد تكون أسّية العدد) — يكفي للتشخيص والإصلاح التكراري.
- لا أوزان زمن/صعوبة على الخطوات؛ تقدير الدقائق يبقى مسؤولية
  `plan_session` في الأصل عند الاندماج.
