"""Runnable demo: successive CAT selections as theta/SE are updated.

Theta/SE values are illustrative inputs (in the real system they come
from AbilityEstimator after each response).  Run:  python3 example.py
"""

from irt_cat_selector import CATSelector, ItemCandidate, should_stop

BANK = [
    ItemCandidate(f"alg{i}", "algebra", discrimination=1.4, difficulty=-2.0 + 0.5 * i)
    for i in range(9)
] + [
    ItemCandidate(f"geo{i}", "geometry", discrimination=1.1, difficulty=-2.0 + 0.5 * i)
    for i in range(9)
]


def main() -> None:
    """Demo: simulate a short adaptive session and print each pick."""
    selector = CATSelector(
        concept_targets={"algebra": 0.6, "geometry": 0.4},
        enemy_pairs=[("alg4", "geo4")],
        top_k=1,
    )
    # (theta_hat, SE) after each administered item — illustrative.
    trajectory = [
        (0.0, 1.0),
        (0.45, 0.72),
        (0.8, 0.55),
        (0.95, 0.42),
        (1.05, 0.31),
        (1.1, 0.28),
    ]
    used: list = []
    for step, (theta, se) in enumerate(trajectory, start=1):
        result = selector.select(theta, BANK, se=se, used_item_ids=used)
        assert result is not None
        used.append(result.item.item_id)
        print(f"step {step}: {result.explanation}")
        print(f"         expected SE after item ~= {result.expected_se_after:.3f}")
        decision = should_stop(se, len(used), target_se=0.30, min_items=5, max_items=20)
        print(f"         stop? {decision.stop} — {decision.reason}")
        if decision.stop:
            break
    print("administered:", used)


if __name__ == "__main__":
    main()
