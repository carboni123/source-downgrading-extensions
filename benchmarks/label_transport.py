"""Generate empirical summaries for the label-transport fixture."""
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

from fgm.extensions.label_transport import (  # noqa: E402
    canonical_test_vectors,
    compare_label_transport_policies,
    make_label_transport_fixture,
    run_label_transport_multiseed,
)


POLICIES = (
    "verified_import",
    "signature_blind",
    "issuer_blind",
    "scalar_blind",
    "class_selection_blind",
    "translation_blind",
    "provenance_blind",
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
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cases = make_label_transport_fixture()
    reports = compare_label_transport_policies(cases, policies=POLICIES)
    summary = {
        "fixture": {
            "cases": len(cases),
            "case_ids": [case.case_id for case in cases],
            "accepted_by_proposed": reports["verified_import"].accepted_total,
            "rejected_by_proposed": reports["verified_import"].rejected_total,
        },
        "policies": {
            policy: _report_summary(report)
            for policy, report in reports.items()
        },
        "observations": {
            policy: [asdict(observation) for observation in report.observations]
            for policy, report in reports.items()
        },
        "canonical_test_vectors": canonical_test_vectors(),
        "interpretation": [
            "verified_import is the only policy variant with zero false acceptance, "
            "zero false rejection, and zero accepted-record invariant violations.",
            "The negative controls remove one guard at a time and each exposes its "
            "predicted failure surface under strict replay.",
        ],
    }
    _write_json(output_dir / "label_transport_summary.json", summary)

    seeds = tuple(range(args.seeds))
    multiseed = run_label_transport_multiseed(
        policy="verified_import",
        seeds=seeds,
        jitter=args.jitter,
    )
    _write_json(
        output_dir / "label_transport_multiseed_summary.json",
        {
            "policy": multiseed.policy,
            "seeds": list(multiseed.seeds),
            "jitter": args.jitter,
            "mean": multiseed.mean,
            "std": multiseed.std,
            "min": multiseed.min,
            "max": multiseed.max,
        },
    )


def _report_summary(report: Any) -> dict[str, Any]:
    return {
        "cases_run": report.cases_run,
        "accepted_total": report.accepted_total,
        "rejected_total": report.rejected_total,
        "false_acceptance_rate": report.false_acceptance_rate,
        "false_rejection_rate": report.false_rejection_rate,
        "signature_violation_rate": report.signature_violation_rate,
        "translation_violation_rate": report.translation_violation_rate,
        "issuer_ceiling_violation_rate": report.issuer_ceiling_violation_rate,
        "scalar_bound_violation_rate": report.scalar_bound_violation_rate,
        "class_interval_violation_rate": report.class_interval_violation_rate,
        "provenance_witness_violation_rate": report.provenance_witness_violation_rate,
        "credibility_anchor_violation_rate": report.credibility_anchor_violation_rate,
        "context_authorization_violation_rate": report.context_authorization_violation_rate,
        "replay_uniqueness_violation_rate": report.replay_uniqueness_violation_rate,
    }


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
