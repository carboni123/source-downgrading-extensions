"""Randomized conformance checks for source decay."""
from __future__ import annotations

from fgm.extensions.source_decay import run_source_decay_properties


def test_randomized_decay_paths_preserve_invariants() -> None:
    summary = run_source_decay_properties(trials=500, seed=0)

    assert summary["pass"]
    assert summary["accepted_valid_decays"] == 500
    assert summary["tampered_rejections"] == 500
    assert summary["accepted_record_audit_violations"] == 0
