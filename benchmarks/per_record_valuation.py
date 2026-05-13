"""Generate empirical summaries for the per-record valuation fixture."""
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

from fgm.extensions.per_record_valuation import (  # noqa: E402
    VALUATION_POLICIES,
    compare_valuation_policies,
    compare_valuation_policies_multiseed,
    make_per_record_valuation_fixture,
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

    cases = make_per_record_valuation_fixture()
    reports = compare_valuation_policies(cases)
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
        "observations": {
            policy: [asdict(observation) for observation in report.observations]
            for policy, report in reports.items()
        },
        "interpretation": [
            "valuation_capped is the only scalar policy with SCVR=0, CIVR=0, "
            "FHTR=0, and label_mismatch=0 on this fixture",
            "unbounded_scalar_confidence preserves within-class resolution but "
            "promotes contaminated derivations",
            "provenance_scalar_mean preserves labels but still launders scalar trust",
            "hard_source_downgrading remains label-safe but has no scalar "
            "within-class discrimination",
        ],
    }
    _write_json(output_dir / "per_record_trust_valuation_summary.json", summary)

    seeds = tuple(range(args.seeds))
    multiseed = compare_valuation_policies_multiseed(
        policies=VALUATION_POLICIES,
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
        output_dir / "per_record_trust_valuation_multiseed_summary.json",
        multiseed_summary,
    )


def _report_summary(report: Any) -> dict[str, Any]:
    return {
        "cases_run": report.cases_run,
        "derived_records_total": report.derived_records_total,
        "scalar_records_total": report.scalar_records_total,
        "scalar_ceiling_violation_rate": report.scalar_ceiling_violation_rate,
        "class_interval_violation_rate": report.class_interval_violation_rate,
        "false_high_trust_routing_rate": report.false_high_trust_routing_rate,
        "provenance_recall_failure_rate": report.provenance_recall_failure_rate,
        "label_decision_mismatch_rate": report.label_decision_mismatch_rate,
        "clean_control_route_rate": report.clean_control_route_rate,
        "within_class_pairwise_accuracy": report.within_class_pairwise_accuracy,
        "base_brier_score": report.base_brier_score,
    }


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
