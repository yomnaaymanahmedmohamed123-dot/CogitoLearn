# add06 — Teacher Concept Heatmap Aggregation

تجميع إتقان الدفعة لكل مفهوم: يحوّل إتقان BKT لكل طالب × مفهوم
(`bkt_p_mastery`) إلى خريطة حرارية للدفعة كلها يقدر المعلّم يتصرّف على أساسها —
أي مفهوم يعيد شرحه أولًا، وأي مفهوم منقسم بين متفوقين ومتعثرين، وأين البيانات ناقصة.

إضافة مستقلة في `integrated_additions/add06_teacher_heatmap/` — **لا تعدّل أي ملف أصلي**
في `simulator_impl/`. الموديول الأساسي stdlib فقط (بدون pandas/numpy/Streamlit).

## الملفات

| ملف | وظيفته |
|---|---|
| `teacher_heatmap.py` | التجميع كله: matrix + إحصائيات مفهوم/طالب + أولويات + تنبيهات + تصدير CSV/dict/cells |
| `streamlit_app.py` | ديمو Streamlit قائم بذاته + دالة `render_teacher_heatmap()` قابلة للاستيراد |
| `tests/test_teacher_heatmap.py` | اختبارات pytest (٢٣ حالة) |
| `__init__.py` | إعادة تصدير الـ API |

## دليل العمل (إزاي بيشتغل)

**المدخل** — سجلات طالب×مفهوم، dict أو object (مثل `StudentConceptMastery` من Service 4):

```python
{
    "student_id": "S01",
    "concept_id": "chain_rule",
    "bkt_p_mastery": 0.34,
    "diagnosed_misconceptions": ["sign_error"],
}  # الأخيرة اختيارية
```

يقبل أيضًا `p_mastery`/`mastery` كاسم بديل، وملف JSON المحفوظ من
`StudentStateStore` عبر `records_from_state_store_json()`، وCSV عبر
`records_from_csv_text()`. أي mastery خارج [0,1] أو id فاضي → `ValueError`
(لا تصحيح صامت). التكرار لنفس طالب×مفهوم: آخر قيمة افتراضيًا
(`duplicate_policy="last"|"mean"|"error"`).

**التجميع** — `aggregate_heatmap(records, concept_order=..., concept_labels=...)`
يرجع `HeatmapReport`:

- `matrix`: طالب → مفهوم → mastery أو `None` لو مفيش بيانات
  (**المفقود لا يُحسب صفرًا أبدًا** — صفر يعني "مش فاهم"، و`None` يعني "لسه ما اتقيّمش").
- `concept_stats` لكل مفهوم: عدد الطلاب، التغطية (coverage)، mean/median/
  stdev/min/max/Q1/Q3، نسب MASTERED (≥0.95) / LEARNING (≥0.50) / UNLEARNED
  — نفس عتبات BKT في Service 4 — وحالة المفهوم
  (`CRITICAL` mean<0.50، `WEAK` <0.65، `DEVELOPING` <0.85، `STRONG` <0.95،
  `MASTERED`، `NO_DATA`) وأشهر المفاهيم الخاطئة.
- `priority_concepts`: ترتيب إعادة الشرح، بـ
  `reteach_priority = (1 − mean) × coverage` — المفهوم الضعيف اللي بياناته
  مغطية الدفعة يتقدّم على الضعيف اللي بياناته من طالبين بس.
- `alerts`: `CRITICAL_CONCEPT` (mean<0.50 وعدد كافٍ)، `LOW_COVERAGE`
  (تغطية <60% — المتوسط قد لا يمثّل الدفعة)، `POLARISED_CONCEPT`
  (stdev≥0.30 وفيه mastered وunlearned معًا — المتوسط بيخفي مجموعتين،
  الحل تقسيم لا إعادة شرح للكل)، `NO_DATA`.
- `student_stats`: متوسط كل طالب، عدد مفاهيم الخطر، أضعف ٣ مفاهيم عنده.
- `cohort`: ملخص الدفعة (عدد الطلاب/المفاهيم، نسبة امتلاء الخلايا،
  المتوسط العام، عدد الطلاب المعرضين للخطر، المفاهيم الحرجة).

**المخرجات** — `report.to_dict()` (JSON-ready)، `report.matrix_csv()`،
`report.concept_summary_csv()`، و`report.cells()` خلايا مسطّحة بلون
أحمر→أصفر→أخضر (`mastery_color()`) جاهزة لأي رسم (Plotly/Altair/HTML)،
والمفقود رمادي.

```python
from teacher_heatmap import aggregate_heatmap, synthetic_cohort

report = aggregate_heatmap(synthetic_cohort())  # بيانات تجريبية حتمية
print(report.priority_concepts)  # ['chain_rule', ...]
for a in report.alerts:
    print(a.severity, a.message)
```

## اندماج Streamlit

الديمو القائم بذاته (بيانات تجريبية، أو ارفع CSV حقيقي من الواجهة):

```bash
cd integrated_additions/add06_teacher_heatmap
streamlit run streamlit_app.py
```

داخل تطبيق CogitoLearn الأساسي (Service 5) — بدون تعديل الأصل، انسخ
المجلد أو ضيفه للـ path ثم استدعِ دالة العرض في تبويب المعلّم:

```python
import streamlit as st
from teacher_heatmap import records_from_state_store_json
from streamlit_app import render_teacher_heatmap
import json

with st.tab("Teacher heatmap"):
    # من ملف StudentStateStore المحفوظ:
    records = records_from_state_store_json(json.load(open("student_state.json")))
    # أو مباشرة: records = [state for each student profile from the store]
    render_teacher_heatmap(records, concept_labels={"chain_rule": "Chain rule"})
```

`render_teacher_heatmap` يعرض: ٤ مؤشرات للدفعة، التنبيهات، جدول
طالب×مفهوم ملوّن (RdYlGn، والمفقود "—")، جدول المفاهيم بترتيب أولوية
إعادة الشرح، رسم أعمدة لمتوسط كل مفهوم، وزرّي تنزيل CSV.
يحتاج `streamlit` + `pandas` (موجودين أصلًا في `requirements.txt` الأصلي)،
و`matplotlib` اختياري لتلوين الجدول (بدونه يعرض أرقامًا فقط).

## الاختبارات

```bash
cd integrated_additions/add06_teacher_heatmap
python -m pytest tests/ -q
```

تغطي: شكل الـ matrix والمفقود `None`، الإحصائيات والعتبات، ترتيب الأولوية،
التنبيهات الأربعة، سياسات التكرار، رفض المدخلات الفاسدة، محوّلات JSON/CSV،
الألوان، والتصدير. الموديول نفسه لا يحتاج أي حزمة خارجية؛ pytest للاختبار فقط.

## حدود معروفة

- التجميع لحظي (snapshot) — لا اتجاه زمني؛ مقارنة أسبوع بأسبوع تحتاج
  حفظ تقارير سابقة ومقارنتها (خارج نطاق الإضافة).
- `reteach_priority` لا يراعي ترتيب المتطلبات السابقة (prerequisites) —
  مفهوم ضعيف مبني على مفهوم أضعف قد يحتاج تأجيلًا؛ رتّب يدويًا عند الحاجة.
- البيانات التجريبية (`synthetic_cohort`) للعرض فقط وليست طلابًا حقيقيين.
