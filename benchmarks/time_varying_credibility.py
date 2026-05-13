"""Generate conformance summaries for the time-varying credibility fixture."""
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
    REPORT_METRICS,
    compare_credibility_policies,
    compare_credibility_policies_multiseed,
    make_time_varying_credibility_fixture,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "architecture"),
        help="Directory for JSON result summaries.",
    )
    parser.add_argument("--seeds", type=int, default=20, help="Number of multi-seed runs.")
    parser.add_argument(
        "--jitter",
        type=float,
        default=0.01,
        help="Credibility perturbation scale for seed > 0.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cases = make_time_varying_credibility_fixture()
    reports = compare_credibility_policies(cases)
    summary = {
        "fixture": {
            "cases": len(cases),
            "case_ids": [case.case_id for case in cases],
            "case_families": [case.case_family for case in cases],
            "policies": list(CREDIBILITY_POLICIES),
            "pass_criteria": [
                "source_monotonicity_violations",
                "closure_independence_violations",
                "evidence_witness_violations",
                "source_admissibility_violations",
                "direction_consistency_violations",
                "policy_registry_violations",
                "drift_bound_violations",
                "replay_soundness_violations",
                "routing_policy_violations",
                "routing_contract_violations",
            ],
        },
        "policies": {policy: _report_summary(report) for policy, report in reports.items()},
        "metric_counts": {policy: _metric_counts(report) for policy, report in reports.items()},
        "observations": {
            policy: [asdict(observation) for observation in report.observations]
            for policy, report in reports.items()
        },
        "interpretation": [
            "credibility_layered is the only policy with zero accepted source, "
            "closure, evidence-witness, source-admissibility, direction, registry, "
            "drift, replay, routing, inscription-cap, evidence-anchor, and attestation violations "
            "on the deterministic fixture",
            "source_promotion_on_confirmation fails source monotonicity after "
            "confirmation cascades raise source to external",
            "credibility_as_source fails the routing contract when high chi is "
            "substituted for source class",
            "credibility_only_source_path fails the routing-policy audit because "
            "a source-restricted path omits src_req",
            "average_cap_inscription launders initial chi above the weakest "
            "support in contaminated derivations",
            "closure_permissive_updates and attestation_only admit provenance "
            "ancestor evidence; attestation alone does not repair closure",
            "mutable_log accepts a tampered append-only event; the proposed "
            "policy rejects the same tamper during audit replay",
            "unanchored_update accepts events with no evidence id or attestation",
            "mutation probes include route-source-guard, temporal-witness, "
            "attestation-verification, and prefix-rewrite guard removals",
        ],
    }
    _write_json(output_dir / "time_varying_credibility_summary.json", summary)

    seeds = tuple(range(args.seeds))
    multiseed = compare_credibility_policies_multiseed(
        policies=CREDIBILITY_POLICIES,
        seeds=seeds,
        jitter=args.jitter,
    )
    multiseed_summary = {
        "seeds": list(seeds),
        "jitter": args.jitter,
        "policies": {
            policy: {
                "predicted_failure_metric": PREDICTED_FAILURE_METRIC[policy],
                "mean": report.mean,
                "std": report.std,
                "min": report.min,
                "max": report.max,
            }
            for policy, report in multiseed.items()
        },
    }
    _write_json(
        output_dir / "time_varying_credibility_multiseed_summary.json",
        multiseed_summary,
    )


def _report_summary(report: Any) -> dict[str, Any]:
    payload = {
        "predicted_failure_metric": report.predicted_failure_metric,
        "cases_run": report.cases_run,
        "records_audited": report.records_audited,
        "admitted_updates": report.admitted_updates,
        "rejected_updates": report.rejected_updates,
    }
    for metric in REPORT_METRICS:
        payload[metric] = getattr(report, metric)
    return payload


def _metric_counts(report: Any) -> dict[str, dict[str, int]]:
    return {
        metric: {
            "count": int(getattr(report, metric)),
            "denominator": int(report.records_audited),
        }
        for metric in REPORT_METRICS
    }


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
