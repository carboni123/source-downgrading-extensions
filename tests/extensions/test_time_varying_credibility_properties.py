"""Randomized conformance tests for time-varying credibility.

The generator builds random source-labelled records, derived update DAGs, and
candidate credibility events. The proposed rule must admit all syntactically
admissible events, reject inadmissible events, and leave no accepted record
with source, closure, replay, routing, attestation, or inscription-cap
violations.
"""
from __future__ import annotations

from fgm.extensions.time_varying_credibility import run_randomized_update_trials


def test_randomized_update_dags_have_no_false_accepts_or_rejects() -> None:
    summary = run_randomized_update_trials(trials=100, seed_start=0)

    assert summary.update_events_attempted == 1200
    assert summary.admissible_events > 0
    assert summary.inadmissible_events > 0
    assert summary.false_positive_rejections == 0
    assert summary.false_negative_admissions == 0
    assert summary.accepted_records_with_audit_violations == 0
    assert summary.records_audited > 0
    for event_type in (
        "in_closure",
        "descendant_closure",
        "shared_provenance",
        "direction_mismatch",
        "unregistered_rule",
    ):
        assert summary.event_type_attempts[event_type] > 0
        assert summary.event_type_inadmissible[event_type] > 0
