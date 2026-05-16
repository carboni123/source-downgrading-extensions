"""Seeded mutation probes for source decay."""
from __future__ import annotations

from fgm.extensions.source_decay import run_source_decay_mutation_catalog


def test_strict_replay_detects_every_source_decay_mutant() -> None:
    summary = run_source_decay_mutation_catalog()

    assert summary["mutants_total"] == 8
    assert summary["mutants_detected"] == 8
    assert summary["detection_rate"] == 1.0
    assert all(mutant["detected"] for mutant in summary["mutants"])
