"""Illustrative demo with SYNTHETIC records only.

These numbers demonstrate the API; they are not measurements of any real
student and must not be quoted as results.
Run:  python example.py
"""

from confidence_calibration import (
    ConfidenceRecord,
    calibration_report,
    personalize_slip_guess,
    recalibrate,
)

# A synthetic overconfident student: says ~0.9, right about half the time,
# at fairly high BKT mastery -> slip-like pattern.
records = [
    ConfidenceRecord(
        confidence=0.9,
        correct=(i % 2 == 0),
        p_mastery=0.85,
        student_id="demo",
        concept_id="demo-concept",
    )
    for i in range(30)
]

report = calibration_report(records)
print("n =", report.n)
print("accuracy =", round(report.accuracy, 3))
print("mean_confidence =", round(report.mean_confidence, 3))
print("overconfidence_gap =", round(report.overconfidence_gap, 3))
print("brier =", round(report.brier, 3))
print("ece =", round(report.ece, 3))
print("confident_wrong =", report.confident_wrong)
print("recalibrated(0.9) =", round(recalibrate(0.9, records), 3))

params = personalize_slip_guess(records)
print("applied =", params.applied, "|", params.reason)
print("p_slip =", round(params.p_slip, 4), "(default 0.10)")
print("p_guess =", round(params.p_guess, 4), "(default 0.20)")
print("state_update =", params.as_state_update())
