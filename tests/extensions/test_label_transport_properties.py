"""Randomized conformance checks for label transport."""
from __future__ import annotations

from fgm.extensions.label_transport import run_label_transport_properties


def test_randomized_import_paths_preserve_transport_invariants() -> None:
    summary = run_label_transport_properties(trials=500, seed=0)

    assert summary["pass"]
    assert summary["accepted_valid_imports"] == 500
    assert summary["tampered_rejections"] == 500
    assert summary["accepted_record_audit_violations"] == 0
