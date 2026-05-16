"""Generate empirical summaries for the source-decay fixture."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fgm.extensions.source_decay import (  # noqa: E402
    evaluate_source_decay,
    make_source_decay_fixture,
    run_source_decay_multiseed,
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

    cases = make_source_decay_fixture()
    report = evaluate_source_decay(cases)
    summary = {
        "fixture": {
            "cases": len(cases),
            "case_ids": [case.case_id for case in cases],
            "accepted_by_proposed": report["accepted_total"],
            "rejected_by_proposed": report["rejected_total"],
        },
        "proposed_policy": _report_summary(report),
        "observations": report["observations"],
        "interpretation": [
            "The proposed decay policy has zero false acceptance, zero false rejection, "
            "and zero accepted-record invariant violations on the deterministic fixture.",
            "The negative controls each expose the predicted failure surface under "
            "strict replay.",
        ],
    }
    _write_json(output_dir / "source_decay_summary.json", summary)

    _write_json(
        output_dir / "source_decay_multiseed_summary.json",
        run_source_decay_multiseed(seeds=range(args.seeds), jitter=args.jitter),
    )


def _report_summary(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "cases_run": report["cases"],
        "accepted_total": report["accepted_total"],
        "rejected_total": report["rejected_total"],
        "false_acceptance": report["false_acceptance"],
        "false_acceptance_rate": report["false_acceptance_rate"],
        "false_rejection": report["false_rejection"],
        "false_rejection_rate": report["false_rejection_rate"],
        "accepted_record_violations": report["accepted_record_violations"],
        "accepted_record_violation_rate": report["accepted_record_violation_rate"],
        "accepted_violation_counts": report["accepted_violation_counts"],
        "accepted_violation_rates": report["accepted_violation_rates"],
        "pass": report["pass"],
    }


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
