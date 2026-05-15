"""Conformance tests for source decay (witness-loss demotion)."""
from __future__ import annotations

from dataclasses import replace

import pytest

from fgm.extensions.per_record_valuation import DEFAULT_CLASS_INTERVALS, trust_rank
from fgm.extensions.source_decay import (
    decay,
    evaluate_source_decay,
    make_source_decay_fixture,
    record_credibility,
    record_tau,
)


def _case(case_id: str):
    cases = {case.case_id: case for case in make_source_decay_fixture()}
    return cases[case_id]


def test_fixture_contains_required_case_families() -> None:
    cases = make_source_decay_fixture()

    assert {case.case_id for case in cases} == {
        "attestation_expiry_decay",
        "invocation_trace_decay",
        "archive_loss_decay",
        "semantic_residue_decay",
        "synthetic_reconstruction_decay",
        "upward_decay",
        "horizontal_relabel",
        "silent_decay",
        "witness_inconsistent",
        "unregistered_reason",
    }


def test_proposed_policy_accepts_only_valid_decays() -> None:
    summary = evaluate_source_decay(make_source_decay_fixture())

    assert summary["pass"]
    assert summary["false_acceptance"] == 0
    assert summary["false_rejection"] == 0
    assert summary["accepted_record_violations"] == 0
    assert summary["accepted_total"] == 5
    assert summary["rejected_total"] == 5


def test_decay_moves_source_strictly_downward() -> None:
    case = _case("attestation_expiry_decay")
    result = decay(case.record, case.event, case.policy)

    assert result.record is not None
    assert trust_rank(result.record.source_label) < trust_rank(case.record.source_label)
    assert result.audit.downward_only_ok and result.audit.no_laundering_ok


def test_decay_preserves_credibility() -> None:
    case = _case("invocation_trace_decay")
    result = decay(case.record, case.event, case.policy)

    assert result.record is not None
    assert record_credibility(result.record) == pytest.approx(
        record_credibility(case.record)
    )
    assert result.audit.credibility_persistence_ok


def test_decay_extends_provenance() -> None:
    case = _case("synthetic_reconstruction_decay")
    result = decay(case.record, case.event, case.policy)

    assert result.record is not None
    assert {*case.record.provenance, case.record.record_id}.issubset(
        set(result.record.provenance)
    )
    assert result.audit.provenance_extension_ok


def test_scalar_reclips_to_post_decay_interval() -> None:
    case = _case("attestation_expiry_decay")
    result = decay(case.record, case.event, case.policy)

    assert result.record is not None
    interval = DEFAULT_CLASS_INTERVALS[result.record.source_label]
    tau_post = record_tau(result.record)
    assert interval.contains(tau_post)
    assert tau_post <= record_tau(case.record) + 1e-12
    assert result.audit.scalar_reclip_ok


@pytest.mark.parametrize(
    "case_id,reason",
    [
        ("upward_decay", "upward_decay"),
        ("horizontal_relabel", "horizontal_relabel"),
        ("silent_decay", "event_integrity"),
        ("witness_inconsistent", "witness_justification"),
        ("unregistered_reason", "witness_justification"),
    ],
)
def test_negative_controls_hit_predicted_failure(case_id: str, reason: str) -> None:
    case = _case(case_id)
    result = decay(case.record, case.event, case.policy)

    assert result.record is None
    assert not result.audit.accepted
    assert result.audit.reason == reason


def test_decay_cannot_launder_source() -> None:
    # Neither an upward move nor a horizontal relabel may produce a record.
    for case_id in ("upward_decay", "horizontal_relabel"):
        case = _case(case_id)
        assert decay(case.record, case.event, case.policy).record is None


def test_tampered_attestation_is_observable_under_replay() -> None:
    case = _case("attestation_expiry_decay")
    forged = replace(case.event, attestation="ff" * 32)
    result = decay(case.record, forged, case.policy)

    assert result.record is None
    assert result.audit.reason == "event_integrity"
