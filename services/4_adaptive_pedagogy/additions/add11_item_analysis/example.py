"""Runnable demo: 40 synthetic students, 5 MCQs, one mis-keyed item.

python3 example.py
"""

from item_analysis import analyze_choices, seed_irt_parameters

KEY = ["A", "B", "C", "A", "B"]
# Item 5 is mis-keyed in KEY: strong students pick D, weak students pick B.
choices = []
for i in range(40):  # i = ability rank, 39 strongest
    row = []
    for j, key in enumerate(KEY):
        threshold = 6 + 6 * j
        if j == 4:
            row.append("D" if i >= 20 else "B")
        else:
            row.append(key if i >= threshold else "D")
    choices.append(row)

result = analyze_choices(
    choices,
    KEY,
    item_ids=[f"q{j + 1}" for j in range(5)],
    option_ids=[["A", "B", "C", "D"]] * 5,
)
print(
    f"students={result.n_students} items={result.n_items} "
    f"mean={result.mean_total} sd={result.sd_total} "
    f"alpha={result.cronbach_alpha} KR-20={result.kr20} SEM={result.sem}"
)
for it in result.items:
    seed = seed_irt_parameters(it)
    print(
        f"{it.item_id}: p={it.difficulty:.2f} ({it.difficulty_label}) "
        f"r_rest={it.corrected_point_biserial:+.2f} D={it.upper_lower_d} "
        f"verdict={it.verdict} flags={it.flags} "
        f"IRT-seed a={seed['discrimination_a']} b={seed['difficulty_b']}"
    )
    for reason in it.reasons:
        print(f"    - {reason}")
for warning in result.warnings:
    print("تحذير:", warning)
