"""دليل عمل سريع: إجابة فيها ادعاء مدعوم + ادعاء برقم مخترع + ادعاء بلا مصدر."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from citation_checker import CitationChecker, EvidenceSpan

spans = [
    EvidenceSpan(
        "lec1-chunk-7",
        "الانحدار الخطي يتنبأ بقيمة مستمرة باستخدام معادلة خطية",
        lecture_id="lec-1",
    ),
    EvidenceSpan(
        "lec1-chunk-9",
        "Gradient descent updates weights with learning rate 0.01 for 100 epochs.",
        lecture_id="lec-1",
    ),
]
answer = (
    "الانحدار الخطي يتنبأ بقيمة مستمرة [lec1-chunk-7]. "
    "Gradient descent uses learning rate 0.5 for 100 epochs [lec1-chunk-9]. "
    "وهو أسرع خوارزمية في العالم."
)

report = CitationChecker(spans).check_answer(answer)
for v in report.verdicts:
    mark = "ACCEPT" if v.accepted else "REJECT"
    reasons = ",".join(r.value for r in v.reasons) or "-"
    print(
        f"[{mark}] support={v.support_score:.2f} reasons={reasons} :: "
        f"{v.claim.statement}"
    )
print(
    f"\naccepted={report.accepted} status={report.status()} "
    f"faithfulness={report.faithfulness_score:.2f}"
)
print(f"grounded_answer: {report.grounded_answer()}")
