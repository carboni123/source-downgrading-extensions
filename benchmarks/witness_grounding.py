"""Regenerate the witness-grounding conformance summary.

Run from the repository root:

    python benchmarks/witness_grounding.py

Writes ``results/architecture/witness_grounding_summary.json``.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fgm.extensions.witness_grounding import (  # noqa: E402
    evaluate_witness_grounding,
    make_witness_grounding_fixture,
    run_selection_dynamics_multiseed,
    run_witness_grounding_multiseed,
    run_witness_grounding_mutation_catalog,
    run_witness_grounding_properties,
    selection_dynamics_worked_example,
)

OUTPUT = ROOT / "results" / "architecture" / "witness_grounding_summary.json"


def _selection_dynamics_section() -> dict:
    """Multi-seed sweep plus a single-seed worked example."""
    multiseed = run_selection_dynamics_multiseed()
    example = selection_dynamics_worked_example()
    return {
        "pass": multiseed["pass"],
        "multiseed": multiseed,
        "worked_example": {
            "seed": example["seed"],
            "grounded": asdict(example["grounded"]),
            "ungrounded": asdict(example["ungrounded"]),
        },
    }


def main() -> None:
    summary = {
        "deterministic": evaluate_witness_grounding(make_witness_grounding_fixture()),
        "properties": run_witness_grounding_properties(trials=200, seed=0),
        "multiseed": {
            key: value
            for key, value in run_witness_grounding_multiseed(
                seeds=tuple(range(20))
            ).items()
            if key != "per_seed"
        },
        "mutation": run_witness_grounding_mutation_catalog(),
        "selection_dynamics": _selection_dynamics_section(),
    }
    summary["all_pass"] = all(
        section["pass"]
        for section in summary.values()
        if isinstance(section, dict)
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w", encoding="ascii") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"wrote {OUTPUT}: all_pass={summary['all_pass']}")


if __name__ == "__main__":
    main()
