"""Generate randomized conformance results for time-varying credibility."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fgm.extensions.time_varying_credibility import (  # noqa: E402
    CREDIBILITY_POLICIES,
    PREDICTED_FAILURE_METRIC,
    compare_credibility_policies,
    make_time_varying_credibility_fixture,
    run_randomized_update_trials,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "architecture"),
        help="Directory for JSON result summaries.",
    )
    parser.add_argument("--trials", type=int, default=500, help="Randomized update DAG trials.")
    parser.add_argument("--seed-start", type=int, default=0, help="First RNG seed.")
    parser.add_argument("--n-base", type=int, default=5, help="Base records per trial.")
    parser.add_argument("--n-derived", type=int, default=8, help="Derived records per trial.")
    parser.add_argument("--n-updates", type=int, default=12, help="Candidate updates per trial.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    randomized = run_randomized_update_trials(
        trials=args.trials,
        seed_start=args.seed_start,
        n_base=args.n_base,
        n_derived=args.n_derived,
        n_updates=args.n_updates,
    )
    deterministic_controls = compare_credibility_policies(
        make_time_varying_credibility_fixture(),
        policies=CREDIBILITY_POLICIES,
    )
    control_probe = {}
    for policy, report in deterministic_controls.items():
        metric = PREDICTED_FAILURE_METRIC[policy]
        control_probe[policy] = {
            "predicted_failure_metric": metric,
            "predicted_failure_count": 0 if metric == "none" else int(getattr(report, metric)),
        }

    summary: dict[str, Any] = {
        "randomized_proposed_rule": asdict(randomized),
        "config": {
            "trials": args.trials,
            "seed_range": [args.seed_start, args.seed_start + args.trials - 1],
            "n_base_records_per_trial": args.n_base,
            "n_derived_records_per_trial": args.n_derived,
            "n_candidate_updates_per_trial": args.n_updates,
        },
        "pass_rates": {
            "admissible_event_acceptance": (
                1.0
                - randomized.false_positive_rejections / randomized.admissible_events
                if randomized.admissible_events
                else None
            ),
            "inadmissible_event_rejection": (
                1.0
                - randomized.false_negative_admissions / randomized.inadmissible_events
                if randomized.inadmissible_events
                else None
            ),
            "accepted_record_audit_conformance": (
                1.0
                - randomized.accepted_records_with_audit_violations
                / randomized.records_audited
                if randomized.records_audited
                else None
            ),
        },
        "deterministic_control_probe": control_probe,
        "interpretation": [
            "The randomized regime tests the proposed rule over generated update "
            "DAGs with admissible and inadmissible candidate events, including "
            "ancestor, descendant, and shared-provenance closure attempts, "
            "direction mismatches, unregistered rules, source-class mismatches, "
            "drift overshoots, unanchored evidence, and retroactive timestamps.",
            "False positives are admissible events rejected by the proposed rule; "
            "false negatives are inadmissible events admitted by the proposed rule.",
            "The deterministic control probe records each negative control's "
            "predicted failure count so the property artifact remains tied to the "
            "eight-policy conformance comparison.",
        ],
    }
    _write_json(
        output_dir / "time_varying_credibility_properties_summary.json",
        summary,
    )


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
