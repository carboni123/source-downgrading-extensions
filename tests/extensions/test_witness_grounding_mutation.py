"""Mutation catalog for witness grounding.

Each mutation breaks one invariant; the catalog confirms a negative control
catches it. A mutation that no control catches is a gap in the fixture.
"""
from __future__ import annotations

from fgm.extensions.witness_grounding import run_witness_grounding_mutation_catalog


def test_every_mutation_is_caught() -> None:
    report = run_witness_grounding_mutation_catalog()
    assert report["pass"]
    assert report["uncaught"] == 0
    assert {m["name"] for m in report["mutations"]} == {
        "witness_ignores_primary_check",
        "guard_admits_ungrounded_upward",
        "selection_ignores_grounding",
    }
    for mutation in report["mutations"]:
        assert mutation["caught"], mutation["name"]
