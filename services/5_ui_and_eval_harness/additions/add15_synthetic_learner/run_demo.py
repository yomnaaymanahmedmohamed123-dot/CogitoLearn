"""Run the default cohort simulation and print/write the actual numbers.

Usage:
    python3 run_demo.py                 # defaults: 200 learners, seed 42
    python3 run_demo.py --oracle        # estimator sees true parameters
    python3 run_demo.py --seed 7 --learners 50 --sessions 4

Writes results.json next to this file (config + metrics + per-session).
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from synthetic_learner import SimulationConfig, simulate


def main() -> None:
    """CLI entry point: run the simulation and print/write metrics."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--learners", type=int, default=200)
    ap.add_argument("--sessions", type=int, default=6)
    ap.add_argument(
        "--opportunities",
        type=int,
        default=5,
        help="opportunities per concept per session",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--p-forget", type=float, default=0.05)
    ap.add_argument(
        "--oracle",
        action="store_true",
        help="estimator uses each learner's true parameters",
    )
    ap.add_argument("--out", default=str(Path(__file__).with_name("results.json")))
    args = ap.parse_args()

    cfg = replace(
        SimulationConfig(),
        n_learners=args.learners,
        n_sessions=args.sessions,
        opportunities_per_session=args.opportunities,
        seed=args.seed,
        p_forget=args.p_forget,
        oracle_estimator=args.oracle,
    )
    result = simulate(cfg)

    print(
        f"learners={cfg.n_learners} concepts={len(cfg.concept_ids)} "
        f"sessions={cfg.n_sessions} opp/concept/session="
        f"{cfg.opportunities_per_session} seed={cfg.seed} "
        f"p_forget={cfg.p_forget} oracle={cfg.oracle_estimator}"
    )
    print("\nper-session (estimate vs true latent state):")
    print(
        f"{'sess':>4} {'obs_acc':>8} {'true_L':>7} {'MAE':>7} "
        f"{'RMSE':>7} {'bias':>8} {'cls@.5':>7} {'AUC':>7}"
    )
    for row in result.per_session:
        print(
            f"{row['session']:>4} {row['accuracy_observed']:>8.4f} "
            f"{row['true_learned_rate_after']:>7.4f} {row['mae']:>7.4f} "
            f"{row['rmse']:>7.4f} {row['bias_mean_est_minus_true']:>+8.4f} "
            f"{row['classify_acc_at_0.5']:>7.4f} "
            f"{(row['auc'] if row['auc'] is not None else float('nan')):>7.4f}"
        )
    print("\noverall:")
    for key, value in result.metrics.items():
        print(f"  {key}: {value}")

    payload = {
        "config": result.config,
        "metrics": result.metrics,
        "per_session": result.per_session,
    }
    Path(args.out).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
