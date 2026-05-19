"""Randomized property tests for witness grounding."""
from __future__ import annotations

from fgm.extensions.witness_grounding import (
    run_witness_grounding_multiseed,
    run_witness_grounding_properties,
)


def test_properties_hold_on_a_single_seed() -> None:
    report = run_witness_grounding_properties(trials=200, seed=0)
    assert report["pass"]
    assert report["trials"] == 200
    assert report["violations"]["closure_soundness"] == 0
    assert report["violations"]["ungrounded_capped_at_infer"] == 0
    assert report["violations"]["witness_monotonicity"] == 0
    assert report["violations"]["gradient_ratio_equivalence"] == 0


def test_properties_hold_across_seeds() -> None:
    report = run_witness_grounding_multiseed(seeds=tuple(range(20)))
    assert report["pass"]
    assert report["n_seeds"] == 20
    assert report["total_violations"] == 0
