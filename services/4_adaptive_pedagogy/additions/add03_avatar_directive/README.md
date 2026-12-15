# إضافة 03 — Avatar Directive Bridge (جسر توجيه الأفاتار)

عقد واحد `AvatarDirective` يحوّل مخرجات المنسّق التربوي (Service 4) والرد
الموثّق (Service 3) إلى كل ما يحتاجه المدرّس المجسّد في نطق واحد:
**نص منطوق** جاهز لـTTS + **انفعال/إيماءة** + **مؤشر بصري** لموضع الدليل،
مع سياق الإتقان والمفهوم الخاطئ لأغراض التدقيق والقياس.

هذه الإضافة مستقلة تمامًا: لا تعدّل أي ملف أصلي، ولا تستورد من المشروع
الأصلي. دوال البناء تقبل كائنًا أو `dict` بنفس أسماء حقول
`ResponseFeedback` / `MCQQuestion` / `VerifiedResponse` الحالية، فالدمج
لاحقًا نقلٌ حرفي لا إعادة كتابة.

## الملفات

| الملف | المحتوى |
|---|---|
| `avatar_directive.py` | العقد (Pydantic v2) + دوال البناء + حمولة الهولوغرام |
| `test_avatar_directive.py` | 29 اختبار pytest |
| `hologram_player.html` | مشغّل هولوغرام offline (أربع لوحات، شخصية عامة، TTS عربي) |
| `test_hologram_player.py` | 8 اختبارات ثابتة لعقد المشغّل |
| `make_demo_directives.py` + `demo_directives.json` | 6 حمولات لكل مسارات الجسر |
| `demo.py` + `example_payload.json` | مثال مشغَّل: تغذية MCQ خاطئة ← توجيه ← حمولة |
| `__init__.py` | إعادة تصدير الواجهة العامة |

## دليل العمل (مُتحقق بالتشغيل)

```bash
PYTHONPATH=$HOME/.local/lib/python3.12/site-packages \
  python3 -m pytest test_avatar_directive.py test_hologram_player.py -q
# 37 passed   (Python 3.12.3, pydantic 2.14.4, pytest 9.2.0)

python demo.py   # يطبع example_payload.json
```

المثال: إجابة خاطئة بمفهوم خاطئ مشخص
`MISC_TOKENIZATION_CONFUSION` وإتقان 0.40←0.35 أنتجت
`intent=CORRECT_MISCONCEPTION`، انفعال `concerned`، إيماءة
`point_to_evidence`، ومؤشر `highlight_span` على `span-1` — انظر
`example_payload.json`.

## العقد باختصار

- `intent`: `EXPLAIN | ENCOURAGE | CORRECT_MISCONCEPTION | ASK_QUESTION |
  HINT | REVIEW_REMINDER | CELEBRATE_MASTERY | ABSTAIN`
- `spoken_text`: ≤600 حرف، بلا Markdown/روابط/أسوار كود (يُرفض عند البناء).
- `emotion` + `emotion_intensity` (0–1) + `gesture` + `speaking_rate`
  (0.75–1.25) + `pause_after_ms`.
- `visual_cue`: `kind` (`none|highlight_span|show_diagram|show_question|
  show_progress`) + `span_id/lecture_id/page_no` + `bbox` مُطبَّع 0–1
  (نفس أسماء حقول `BoundingBox` الأصلية) أو `start_ms/end_ms` لدليل
  صوتي/مرئي.
- `grounding_span_ids`، `misconception_id`، `mastery_before/after`،
  `next_action`، `schema_version="1.0"`، نموذج مجمّد (`frozen`) ويرفض
  الحقول المجهولة — بنفس أسلوب `common/contracts.py`.

### سياسة التأريض مفروضة داخل العقد نفسه

1. `EXPLAIN` و`CORRECT_MISCONCEPTION` **يستحيل بناؤهما** دون
   `grounding_span_id` واحد على الأقل — الأفاتار لا ينطق محتوى مقرر بلا دليل.
2. `CORRECT_MISCONCEPTION` يستحيل دون `misconception_id` مشخص.
3. `ABSTAIN` يستحيل مع أي دليل أو مؤشر بصري — عند امتناع الاسترجاع يقول
   الأفاتار ذلك صراحة بدل الارتجال.
4. إيماءة `point_to_evidence` تستحيل دون مؤشر بصري فعلي.
5. في `from_verified_response` تُؤخذ الأدلة من الادعاءات
   `is_entailed=True` فقط؛ رد موثّق بلا ادعاء مستلزَم يتحول تلقائيًا
   إلى `ABSTAIN`. وإجابة خاطئة بلا تشخيص/دليل تتحول إلى تشجيع + إعادة
   محاولة، لا تصحيح مختلق.

## الاندماج (عند الدمج في المستودع — لم يُنفَّذ هنا)

### 1) `common/contracts.py`

أضف قسمًا سادسًا «Avatar Directive Contracts» بنقل الـenums و
`NormalisedBBox` و`VisualCue` و`AvatarDirective` حرفيًا من
`avatar_directive.py` (لا تعارض أسماء مع العقود الحالية؛
`NormalisedBBox` منفصل عن `BoundingBox` لأن إحداثياته مُطبَّعة ومفحوصة).
دوال البناء تبقى في وحدة خدمة (مثلًا
`services/4_adaptive_pedagogy/avatar_bridge.py`) تستورد العقد من
`common.contracts` — العقد في `common`، والمنطق في الخدمة، بلا دورات استيراد.

### 2) `pedagogy_router` (Service 5 — FastAPI)

ملحوظة: لا يوجد `pedagogy_router.py` في النسخة المحلية المفحوصة؛ المسار
التالي هو الإضافة المقترحة في راوتر البيداغوجيا ببوابة Service 5:

```python
from fastapi import APIRouter
from common.contracts import AvatarDirective, MCQQuestion
from avatar_bridge import from_mcq_feedback, from_due_reviews, to_hologram_payload

router = APIRouter(prefix="/pedagogy", tags=["avatar"])


class McqDirectiveRequest(BaseModel):
    feedback: ResponseFeedback  # مخرج PedagogyCoordinator الحالي
    question: MCQQuestion | None = None


@router.post("/avatar-directive/mcq-feedback", response_model=AvatarDirective)
def mcq_directive(req: McqDirectiveRequest):
    return from_mcq_feedback(req.feedback, req.question)


@router.get("/avatar-directive/due-reviews/{student_id}")
def due_directive(student_id: str):
    due = coordinator.get_due_reviews(student_id)
    return to_hologram_payload(from_due_reviews(student_id, due))
```

نفس النمط لمسار `/rag/chat`: مرّر `VerifiedResponse` إلى
`from_verified_response` فيحصل العميل على توجيه شرح مؤرّض أو امتناع صريح.

### 3) صفحة الهولوغرام (Pepper's Ghost)

تستهلك الصفحة `to_hologram_payload(directive)` فقط — لا تعرف شيئًا عن
BKT/FSRS. الحمولة تحمل `pyramid: {background:"#000000", views:4,
rotations_deg:[0,90,180,270]}` مطابقة لدليل الهرم (خلفية سوداء نقية،
4 نسخ مدوّرة)، و`visual` لإبراز موضع الدليل بجانب الهرم:

```js
const p = await (await fetch("/pedagogy/avatar-directive/due-reviews/s1")).json();
renderPyramid(p.pyramid);                    // 4 نسخ مدوّرة على أسود
setAvatarState(p.emotion, p.gesture);        // محوّل المزود: Anam / فيديو offline / WebGL
if (p.visual.kind === "highlight_span")
  highlightEvidence(p.visual.span_id, p.visual.page_no, p.visual.bbox);
speak(p.text, { lang: p.tts.language, rate: p.tts.rate });  // TTS أو SDK الأفاتار
```

`emotion`/`gesture` قيم محايدة للمزود عمدًا: محوّل رقيق واحد يربطها
بأصول الأفاتار الحي أو بنك الفيديو غير المتصل، فتبديل المزود لا يمس
العقد ولا المنسّق. تنبيه موثق في سجلات المشروع: استخدام صورة/صوت شخص
حقيقي في الأفاتار متوقف على موافقة موثقة؛ حتى توثيقها يعمل الجسر مع
أفاتار عام بنفس العقد دون أي تغيير.

## قيمة للورقة / ما يُقاس

- كل نطق مسجل بعقده: توزيع `intent`، معدل `ABSTAIN`، نسبة التصحيحات
  المؤرّضة، و`mastery_before/after` لكل توجيه — أساس Ablation
  «أفاتار موجَّه بنموذج الطالب مقابل أفاتار نصي ثابت».
- سياسة التأريض قابلة للفحص آليًا: صفر توجيهات شرح بلا دليل بحكم البناء،
  لا بحكم المراجعة.

## حدود صريحة

- لا TTS ولا lip-sync ولا رندر داخل الوحدة — عقد + بناء + حمولة فقط.
- `bbox`/`page_no`/التوقيتات تمرَّر كما هي من `EvidenceSpan`؛ تعبئتها
  فعليًا من الاسترجاع خطوة الدمج في الراوتر.
- النصوص العربية الافتراضية قوالب قصيرة؛ صياغة أغنى تأتي من
  `feedback_message`/`verified_answer` الحاليين بعد تنظيف Markdown وقصّ
  عند حد جملة (≤600 حرف).
