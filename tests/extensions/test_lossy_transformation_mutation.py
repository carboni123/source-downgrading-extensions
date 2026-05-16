"""Seeded mutation probes for lossy memory transformation.

Each probe removes one guard and confirms strict replay still rejects the
unsafe record -- evidence that every guard in the specification is
load-bearing, not decorative.
"""
from __future__ import annotations

from fgm.extensions.lossy_transformation import run_lossy_transformation_mutation_catalog


def test_strict_replay_detects_every_lossy_transformation_mutant() -> None:
    summary = run_lossy_transformation_mutation_catalog()

    assert summary["mutants_total"] == 7
    assert summary["mutants_detected"] == 7
    assert summary["detection_rate"] == 1.0
    assert all(mutant["detected"] for mutant in summary["mutants"])
