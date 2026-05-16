"""Conformance tests for lossy memory transformation (re-encoding integrity)."""
from __future__ import annotations

from dataclasses import replace

import pytest

from fgm.extensions.per_record_valuation import DEFAULT_CLASS_INTERVALS, trust_rank
from fgm.extensions.lossy_transformation import (
    KIND_LOSSLESS,
    REPLAY_ACCEPT,
    SOURCE_INFERENCE,
    SOURCE_RETRIEVED_MEMORY,
    audit_replay,
    evaluate_lossy_transformation,
    make_lossy_transformation_fixture,
    record_context,
    record_credibility,
    record_tau,
    transform,
)


def _case(case_id: str):
    cases = {case.case_id: case for case in make_lossy_transformation_fixture()}
    return cases[case_id]


def test_fixture_contains_required_case_families() -> None:
    cases = make_lossy_transformation_fixture()

    assert {case.case_id for case in cases} == {
        "verified_lossless",
        "summarization",
        "metadata_preserving_lossy",
        "embedding_artifact",
        "schema_migration",
        "partial_witness_corruption",
        "false_lossless_claim",
        "upward_transformation",
        "scalar_inflation",
        "silent_transformation",
        "metadata_dropping",
        "best_survivor_promotion",
        "credibility_as_source",
        "unresolved_policy",
    }


def test_proposed_policy_accepts_only_valid_transformations() -> None:
    summary = evaluate_lossy_transformation(make_lossy_transformation_fixture())

    assert summary["pass"]
    assert summary["false_acceptance"] == 0
    assert summary["false_rejection"] == 0
    assert summary["outcome_mismatch"] == 0
    assert summary["reason_mismatch"] == 0
    assert summary["accepted_total"] == 6
    assert summary["quarantined_total"] == 2
    assert summary["rejected_total"] == 6


def test_verified_lossless_is_integrity_transparent() -> None:
    case = _case("verified_lossless")
    result = transform(case.pre_record, case.post_record, case.event, case.policy)

    assert result.record is not None
    assert case.event.kind == KIND_LOSSLESS
    assert result.record.source_label == case.pre_record.source_label
    assert record_tau(result.record) == pytest.approx(record_tau(case.pre_record))
    assert record_credibility(result.record) == pytest.approx(
        record_credibility(case.pre_record)
    )


def test_summarization_matches_paper_worked_example() -> None:
    # Manuscript section "Worked Examples": an external record summarized
    # routes as inference, scalar clipped to at most 0.60.
    case = _case("summarization")
    result = transform(case.pre_record, case.post_record, case.event, case.policy)

    assert result.record is not None
    assert case.pre_record.source_label == "external"
    assert result.record.source_label == SOURCE_INFERENCE
    assert record_tau(result.record) <= 0.60 + 1e-9


def test_lossy_outputs_are_bounded_derivations() -> None:
    for case in make_lossy_transformation_fixture():
        if case.expected_outcome != REPLAY_ACCEPT or case.event.kind == KIND_LOSSLESS:
            continue
        audit = audit_replay(case.pre_record, case.post_record, case.event, case.policy)
        # Never above the candidate source bound, never above the input.
        assert trust_rank(audit.source_post) <= trust_rank(audit.allowed_source)
        assert trust_rank(audit.source_post) <= trust_rank(case.pre_record.source_label)


def test_witness_ceiling_pulls_below_operation_ceiling() -> None:
    # partial_witness_corruption: an unverified context witness caps the
    # record at inference, below the schema-migration ceiling.
    case = _case("partial_witness_corruption")
    audit = audit_replay(case.pre_record, case.post_record, case.event, case.policy)

    assert audit.accepted
    assert audit.witness_ceiling == SOURCE_INFERENCE
    assert audit.source_post == SOURCE_INFERENCE
    assert trust_rank(SOURCE_INFERENCE) < trust_rank(SOURCE_RETRIEVED_MEMORY)
    # The unverified context survives only as a non-authoritative annotation.
    assert record_context(case.post_record) is None


def test_scalar_stays_inside_post_source_interval() -> None:
    for case in make_lossy_transformation_fixture():
        if case.expected_outcome != REPLAY_ACCEPT:
            continue
        result = transform(case.pre_record, case.post_record, case.event, case.policy)
        assert result.record is not None
        interval = DEFAULT_CLASS_INTERVALS[result.record.source_label]
        assert interval.contains(record_tau(result.record))


@pytest.mark.parametrize(
    "case_id,outcome,reason",
    [
        ("false_lossless_claim", "reject", "lossless_transparency"),
        ("upward_transformation", "reject", "no_laundering"),
        ("scalar_inflation", "reject", "scalar_reclip"),
        ("silent_transformation", "reject", "event_integrity"),
        ("metadata_dropping", "quarantine", "metadata_dropping"),
        ("best_survivor_promotion", "reject", "derivation_bound"),
        ("credibility_as_source", "reject", "credibility_bound"),
        ("unresolved_policy", "quarantine", "policy_unresolved"),
    ],
)
def test_negative_controls_hit_predicted_failure(
    case_id: str, outcome: str, reason: str
) -> None:
    case = _case(case_id)
    result = transform(case.pre_record, case.post_record, case.event, case.policy)

    assert result.record is None
    assert result.audit.outcome == outcome
    assert result.audit.reason == reason


def test_transformation_cannot_raise_source_class() -> None:
    case = _case("upward_transformation")
    result = transform(case.pre_record, case.post_record, case.event, case.policy)

    assert result.record is None
    assert not result.audit.no_laundering_ok


def test_tampered_attestation_is_observable_under_replay() -> None:
    case = _case("summarization")
    forged = replace(case.event, attestation="ff" * 32)
    result = transform(case.pre_record, case.post_record, forged, case.policy)

    assert result.record is None
    assert result.audit.reason == "event_integrity"


def test_post_identifier_substitution_is_rejected() -> None:
    # The event binds id(r_post); swapping the post record under a validly
    # signed event is a static replay failure.
    case = _case("summarization")
    swapped = replace(case.post_record, record_id="unrelated_record")
    result = transform(case.pre_record, swapped, case.event, case.policy)

    assert result.record is None
    assert result.audit.reason == "identifier_mismatch"
