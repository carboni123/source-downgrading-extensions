"""Property-based conformance summary for context-dependent valuation.

Runs many randomized trials of the property-based test generators and writes
results/architecture/context_dependent_valuation_properties_summary.json so
that the paper has a citable conformance artifact for the randomized regime.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TESTS = ROOT / "tests" / "extensions"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

# Reuse the test harness's trial machinery so the benchmark and the unit
# tests cannot drift apart.
from test_context_dependent_valuation_properties import _trial  # type: ignore  # noqa: E402


PROPERTIES = (
    "non_amp",
    "class_consistent",
    "source_within_permitted",
    "authorized",
    "hash_verified",
    "replay_ok",
    "prov_ok",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "architecture"),
        help="Directory for JSON result summaries.",
    )
    parser.add_argument("--trials", type=int, default=500, help="Number of random trials.")
    parser.add_argument("--n-base", type=int, default=5, help="Base records per trial.")
    parser.add_argument("--n-derived", type=int, default=10, help="Derivation steps per trial.")
    parser.add_argument("--n-contexts", type=int, default=3, help="Contexts per trial.")
    parser.add_argument("--seed-start", type=int, default=0, help="First RNG seed.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    trial_count = int(args.trials)
    seed_range = (args.seed_start, args.seed_start + trial_count - 1)
    derivation_count = 0
    skipped_due_to_preconditions = 0
    pass_counts: dict[str, int] = {p: 0 for p in PROPERTIES}
    fail_seeds: dict[str, list[int]] = {p: [] for p in PROPERTIES}

    for offset in range(trial_count):
        seed = args.seed_start + offset
        # ``_trial`` already returns one result dict per completed derivation.
        # Skipped (precondition-failing) derivations are simply absent from the
        # returned list, which is the same accounting the unit tests use.
        results = _trial(
            seed,
            n_base=args.n_base,
            n_derived=args.n_derived,
            n_contexts=args.n_contexts,
        )
        completed_in_trial = len(results)
        derivation_count += completed_in_trial
        # n_derived attempted per trial; the rest were skipped.
        skipped_due_to_preconditions += args.n_derived - completed_in_trial
        for d in results:
            for prop in PROPERTIES:
                if d[prop]:
                    pass_counts[prop] += 1
                else:
                    fail_seeds[prop].append(seed)

    summary: dict[str, Any] = {
        "trials": trial_count,
        "seed_range": list(seed_range),
        "config": {
            "n_base_records_per_trial": args.n_base,
            "n_derivations_attempted_per_trial": args.n_derived,
            "n_contexts_per_valuation": args.n_contexts,
        },
        "totals": {
            "derivations_attempted": trial_count * args.n_derived,
            "derivations_completed": derivation_count,
            "derivations_skipped_due_to_preconditions": skipped_due_to_preconditions,
            "precondition_rejection_rate": (
                skipped_due_to_preconditions / (trial_count * args.n_derived)
                if trial_count and args.n_derived
                else None
            ),
        },
        "property_pass_rates": {
            prop: (pass_counts[prop] / derivation_count if derivation_count else None)
            for prop in PROPERTIES
        },
        "property_pass_counts": pass_counts,
        "property_fail_seeds": {prop: fail_seeds[prop][:10] for prop in PROPERTIES},
        "interpretation": [
            "Each derivation is one independent test of the context-capped "
            "rule under a randomly generated valuation policy and derivation "
            "DAG. The properties verified are scalar non-amplification, class "
            "consistency, permitted source label, authorization, policy-hash "
            "verification, local replay, and exact provenance witness.",
            "All property pass rates equal 1.0 when context-capped inscription "
            "satisfies the formal invariants over the randomized regime; any "
            "rate below 1.0 indicates a falsifying seed listed in "
            "property_fail_seeds for diagnostic replay.",
            "Skipped derivations are expected precondition rejections: no "
            "inscription is produced when a contributor lacks tau for the "
            "chosen context.",
        ],
    }
    _write_json(
        output_dir / "context_dependent_valuation_properties_summary.json",
        summary,
    )


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
