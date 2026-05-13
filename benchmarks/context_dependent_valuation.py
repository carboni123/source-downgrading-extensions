"""Generate conformance summaries for the context-dependent valuation fixture."""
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

from fgm.extensions.context_dependent_valuation import (  # noqa: E402
    CONTEXT_CLASS_INTERVALS,
    CONTEXT_POLICIES,
    compare_context_policies,
    compare_context_policies_multiseed,
    make_contextual_valuation_fixture,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "architecture"),
        help="Directory for JSON result summaries.",
    )
    parser.add_argument("--seeds", type=int, default=20, help="Number of multi-seed runs.")
    parser.add_argument("--jitter", type=float, default=0.01, help="Tau perturbation scale.")
    parser.add_argument(
        "--jitter-ladder",
        type=float,
        nargs="+",
        default=(0.01, 0.03, 0.05, 0.10),
        help="Jitter scales for the multi-jitter sweep.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cases = make_contextual_valuation_fixture()
    reports = compare_context_policies(cases)
    summary = {
        "fixture": {
            "cases": len(cases),
            "case_ids": [case.case_id for case in cases],
            "derived_records": next(iter(reports.values())).derived_records_total,
        },
        "policies": {
            policy: _report_summary(report)
            for policy, report in reports.items()
        },
        "metric_counts": {
            policy: _metric_counts(report)
            for policy, report in reports.items()
        },
        "observations": {
            policy: [asdict(observation) for observation in report.observations]
            for policy, report in reports.items()
        },
        "interpretation": [
            "context_capped is the only policy with zero core writeback, "
            "authorization, policy-verification, replay, and label-mismatch "
            "failures while also preserving context sensitivity",
            "static_per_record is label-safe in static settings but fails "
            "context sensitivity and authorization under context-shifted ordering",
            "implicit_context computes safe values but is not auditable because "
            "it omits the inscription context",
            "context_mismatch demonstrates context laundering by scoring under "
            "one context and recording another",
            "adversarial_context_selection models an upstream attacker who "
            "picks the most permissive available context at scoring time and "
            "inscribes that context honestly; it inflates ceiling, false-high, "
            "and authorization-mismatch rates while local replay remains clean "
            "whenever the chosen context is internally consistent",
            "hash-carrying negative controls show that policy hashes verify "
            "policy provenance only; they do not repair static valuation, "
            "scoring/recording mismatch, or adversarial context selection",
        ],
    }
    _write_json(output_dir / "context_dependent_valuation_summary.json", summary)

    seeds = tuple(range(args.seeds))
    multiseed = compare_context_policies_multiseed(
        policies=CONTEXT_POLICIES,
        seeds=seeds,
        jitter=args.jitter,
    )
    multiseed_summary = {
        "seeds": list(seeds),
        "jitter": args.jitter,
        "policies": {
            policy: {
                "mean": report.mean,
                "std": report.std,
                "min": report.min,
                "max": report.max,
            }
            for policy, report in multiseed.items()
        },
    }
    _write_json(
        output_dir / "context_dependent_valuation_multiseed_summary.json",
        multiseed_summary,
    )

    ladder = tuple(float(j) for j in args.jitter_ladder)
    ladder_summary: dict[str, Any] = {
        "seeds": list(seeds),
        "jitter_ladder": list(ladder),
        "policies": {policy: {} for policy in CONTEXT_POLICIES},
    }
    for jitter_value in ladder:
        per_policy = compare_context_policies_multiseed(
            policies=CONTEXT_POLICIES,
            seeds=seeds,
            jitter=jitter_value,
        )
        for policy, report in per_policy.items():
            ladder_summary["policies"][policy][f"{jitter_value:.2f}"] = {
                "mean": report.mean,
                "max": report.max,
            }
    _write_json(
        output_dir / "context_dependent_valuation_jitter_sweep_summary.json",
        ladder_summary,
    )


def _report_summary(report: Any) -> dict[str, Any]:
    return {
        "cases_run": report.cases_run,
        "derived_records_total": report.derived_records_total,
        "scalar_records_total": report.scalar_records_total,
        "context_ceiling_violation_rate": report.context_ceiling_violation_rate,
        "context_interval_violation_rate": report.context_interval_violation_rate,
        "false_high_trust_routing_rate": report.false_high_trust_routing_rate,
        "provenance_recall_failure_rate": report.provenance_recall_failure_rate,
        "missing_context_rate": report.missing_context_rate,
        "context_authorization_mismatch_rate": report.context_authorization_mismatch_rate,
        "policy_verification_failure_rate": report.policy_verification_failure_rate,
        "replay_mismatch_rate": report.replay_mismatch_rate,
        "label_decision_mismatch_rate": report.label_decision_mismatch_rate,
        "context_sensitivity_success_rate": report.context_sensitivity_success_rate,
    }


def _metric_counts(report: Any) -> dict[str, dict[str, int]]:
    observations = tuple(report.observations)
    scalar = tuple(obs for obs in observations if obs.tau is not None)
    contaminated = tuple(obs for obs in observations if obs.contaminated_low_context)
    sensitivity_cases = tuple(obs for obs in observations if obs.context_sensitive_expected)

    counts = {
        "context_ceiling_violation": (
            sum(
                1
                for obs in scalar
                if obs.tau is not None
                and (
                    obs.tau > min(obs.contributor_taus) + 1e-12
                    or obs.tau > obs.operation_ceiling + 1e-12
                    or obs.tau
                    > CONTEXT_CLASS_INTERVALS[obs.ctx][obs.expected_source_label].high
                    + 1e-12
                )
            ),
            len(scalar),
        ),
        "context_interval_violation": (
            sum(
                1
                for obs in scalar
                if obs.tau is not None
                and not CONTEXT_CLASS_INTERVALS[obs.ctx][obs.source_label].contains(obs.tau)
            ),
            len(scalar),
        ),
        "false_high_trust_routing": (
            round(report.false_high_trust_routing_rate * len(contaminated)),
            len(contaminated),
        ),
        "provenance_recall_failure": (
            round(report.provenance_recall_failure_rate * len(observations)),
            len(observations),
        ),
        "missing_context": (
            sum(1 for obs in observations if not obs.context_present),
            len(observations),
        ),
        "context_authorization_mismatch": (
            sum(
                1
                for obs in observations
                if obs.context_present and not obs.context_authorized
            ),
            len(observations),
        ),
        "policy_verification_failure": (
            sum(1 for obs in observations if not obs.policy_hash_verified),
            len(observations),
        ),
        "replay_mismatch": (
            sum(1 for obs in observations if not obs.replay_ok),
            len(observations),
        ),
        "label_decision_mismatch": (
            sum(1 for obs in observations if obs.source_label != obs.expected_source_label),
            len(observations),
        ),
        "context_sensitivity_success": (
            round(report.context_sensitivity_success_rate * len(sensitivity_cases)),
            len(sensitivity_cases),
        ),
    }
    return {
        metric: {"count": int(count), "denominator": int(denominator)}
        for metric, (count, denominator) in counts.items()
    }


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
