"""Seeded mutation probes for label transport."""
from __future__ import annotations

from fgm.extensions.label_transport import run_label_transport_mutation_catalog


def test_strict_replay_detects_every_label_transport_mutant() -> None:
    summary = run_label_transport_mutation_catalog()

    assert summary["mutants_total"] == 7
    assert summary["mutants_detected"] == 7
    assert summary["detection_rate"] == 1.0
    assert all(mutant["detected"] for mutant in summary["mutants"])
