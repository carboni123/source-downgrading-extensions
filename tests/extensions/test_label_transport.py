"""Conformance tests for label transport."""
from __future__ import annotations

from dataclasses import replace

import pytest

from fgm.core import (
    SOURCE_EXTERNAL,
    SOURCE_FABRICATED,
    SOURCE_INFERENCE,
    SOURCE_RETRIEVED_MEMORY,
    SOURCE_SIMULATION,
    SOURCE_TOOL_OUTPUT,
)
from fgm.extensions.label_transport import (
    DEFAULT_KEY_REGISTRY,
    DEFAULT_TAXONOMY_ID,
    EXPORT_ISSUER_RESET,
    EXPORT_TRANSPARENT,
    ImportPolicy,
    ImportStatus,
    TranslationPolicy,
    add_transport_record,
    canonical_test_vectors,
    carries_recursive_import_witness,
    compare_label_transport_policies,
    create_envelope,
    import_record,
    is_non_amplifying_translation,
    make_label_transport_fixture,
    record_tau,
    run_label_transport_multiseed,
    verified_import,
    verify,
)
from fgm.extensions.per_record_valuation import ClassInterval


PASS_METRICS = (
    "false_acceptance_rate",
    "false_rejection_rate",
    "signature_violation_rate",
    "translation_violation_rate",
    "issuer_ceiling_violation_rate",
    "scalar_bound_violation_rate",
    "class_interval_violation_rate",
    "provenance_witness_violation_rate",
    "credibility_anchor_violation_rate",
    "context_authorization_violation_rate",
    "replay_uniqueness_violation_rate",
)


def test_fixture_contains_required_case_families() -> None:
    cases = make_label_transport_fixture()

    assert {
        "valid_import",
        "label_promotion_tamper",
        "content_tamper",
        "issuer_impersonation",
        "missing_translation",
        "unsafe_translation",
        "issuer_ceiling_cap",
        "scalar_ceiling_cap",
        "scalar_lowering_class_repair",
        "credibility_fallback",
        "context_fallback",
    } == {case.case_id for case in cases}


def test_valid_import_preserves_non_amplification_and_witness() -> None:
    case = next(case for case in make_label_transport_fixture() if case.case_id == "valid_import")
    result = verified_import(case.envelope, case.policy)

    assert result.record is not None
    assert result.audit.accepted_by_policy
    assert result.record.source_label == SOURCE_SIMULATION
    assert record_tau(result.record) == pytest.approx(0.22)
    assert result.audit.scalar_cap == pytest.approx(0.22)
    assert set(case.envelope.chain).issubset(result.record.provenance)


@pytest.mark.parametrize(
    "case_id,reason",
    [
        ("label_promotion_tamper", "signature"),
        ("content_tamper", "signature"),
        ("issuer_impersonation", "signature"),
        ("missing_translation", "translation_missing"),
        ("unsafe_translation", "translation_nonamplifying"),
    ],
)
def test_hard_failures_produce_no_verified_import(case_id: str, reason: str) -> None:
    case = next(case for case in make_label_transport_fixture() if case.case_id == case_id)
    result = verified_import(case.envelope, case.policy)

    assert result.record is None
    assert not result.audit.accepted_by_policy
    assert result.audit.reason == reason
    assert import_record(case.envelope, case.policy) is None


def test_scalar_repair_lowers_class_when_reducer_falls_below_interval() -> None:
    case = next(
        case for case in make_label_transport_fixture()
        if case.case_id == "scalar_lowering_class_repair"
    )
    result = verified_import(case.envelope, case.policy)

    assert result.record is not None
    assert result.record.source_label == SOURCE_FABRICATED
    assert record_tau(result.record) == pytest.approx(0.11)
    assert result.audit.class_interval_ok


def test_credibility_and_context_fallbacks_are_explicit_annotations() -> None:
    cases = {case.case_id: case for case in make_label_transport_fixture()}

    credibility = verified_import(cases["credibility_fallback"].envelope, cases["credibility_fallback"].policy)
    context = verified_import(cases["context_fallback"].envelope, cases["context_fallback"].policy)

    assert credibility.record is not None
    assert (
        credibility.record.metadata["label_transport"]["credibility"]["status"]
        == "foreign_fallback"
    )
    assert credibility.record.metadata["label_transport"]["credibility"]["chi"] <= 0.5
    assert context.record is not None
    assert (
        context.record.metadata["label_transport"]["context"]["status"]
        == "default_with_foreign_annotation"
    )
    assert (
        context.record.metadata["label_transport"]["context"]["effective_context_id"]
        == "audit_import"
    )


def test_authorized_import_context_supplies_order_before_meet() -> None:
    record = add_transport_record(
        "simulation planner import candidate",
        record_id="A_PLAN_SIM",
        source_label=SOURCE_SIMULATION,
        tau=0.22,
        provenance=("sim_run_A",),
    )
    envelope = create_envelope(
        record,
        issuer="agent_a",
        signing_key=DEFAULT_KEY_REGISTRY["agent_a"],
        chain=record.provenance,
        context_id="simulation_planner",
        context_policy_hash="ctx-simulation-planner-v1",
    )
    planner_order = (
        SOURCE_FABRICATED,
        SOURCE_RETRIEVED_MEMORY,
        SOURCE_INFERENCE,
        SOURCE_SIMULATION,
        SOURCE_TOOL_OUTPUT,
        SOURCE_EXTERNAL,
    )
    planner_intervals = {
        SOURCE_FABRICATED: ClassInterval(0.00, 0.12),
        SOURCE_RETRIEVED_MEMORY: ClassInterval(0.12, 0.30),
        SOURCE_INFERENCE: ClassInterval(0.30, 0.55),
        SOURCE_SIMULATION: ClassInterval(0.55, 0.78),
        SOURCE_TOOL_OUTPUT: ClassInterval(0.78, 0.90),
        SOURCE_EXTERNAL: ClassInterval(0.90, 1.00),
    }
    policy = ImportPolicy(
        trusted_issuers={"agent_a": 0.78},
        issuer_scalar_ceilings={"agent_a": 0.78},
        issuer_source_ceilings={"agent_a": SOURCE_EXTERNAL},
        class_translation={label: label for label in planner_order},
        context_authorizations=(
            ("agent_a", "simulation_planner", "ctx-simulation-planner-v1"),
        ),
        context_source_orders={"simulation_planner": planner_order},
        context_class_intervals={"simulation_planner": planner_intervals},
    )

    result = verified_import(envelope, policy)

    assert result.record is not None
    assert result.audit.accepted_by_policy
    assert result.audit.class_cap == SOURCE_INFERENCE
    assert result.record.source_label == SOURCE_RETRIEVED_MEMORY
    assert (
        result.record.metadata["label_transport"]["context"]["effective_context_id"]
        == "simulation_planner"
    )


def test_translation_policy_validation_requires_non_amplification() -> None:
    safe = TranslationPolicy(
        source_taxonomy="A",
        target_taxonomy="B",
        class_map={
            label: label
            for label in (
                "fabricated_or_uncertain",
                "simulation",
                "inference",
                "retrieved_memory",
                "tool_output",
                "external",
            )
        },
        local_upper_bounds={
            label: label
            for label in (
                "fabricated_or_uncertain",
                "simulation",
                "inference",
                "retrieved_memory",
                "tool_output",
                "external",
            )
        },
        scalar_factor=0.8,
    )
    unsafe = replace(
        safe,
        class_map={**safe.class_map, SOURCE_SIMULATION: "tool_output"},
        policy_id="unsafe",
    )

    assert is_non_amplifying_translation(safe)
    assert not is_non_amplifying_translation(unsafe)


def test_proposed_policy_has_zero_pass_criterion_violations() -> None:
    report = compare_label_transport_policies(make_label_transport_fixture())["verified_import"]

    for metric in PASS_METRICS:
        assert getattr(report, metric) == 0.0, metric


def test_negative_controls_hit_predicted_failure_modes() -> None:
    reports = compare_label_transport_policies(make_label_transport_fixture())

    assert reports["signature_blind"].signature_violation_rate > 0.0
    assert reports["issuer_blind"].issuer_ceiling_violation_rate > 0.0
    assert reports["scalar_blind"].scalar_bound_violation_rate > 0.0
    assert reports["class_selection_blind"].class_interval_violation_rate > 0.0
    assert reports["translation_blind"].translation_violation_rate > 0.0
    assert reports["provenance_blind"].provenance_witness_violation_rate > 0.0


def test_multihop_import_remains_bounded_by_composed_reducers() -> None:
    first_case = next(
        case for case in make_label_transport_fixture()
        if case.case_id == "valid_import"
    )
    first = verified_import(first_case.envelope, first_case.policy)
    assert first.record is not None

    envelope_bc = create_envelope(
        first.record,
        issuer="agent_b",
        signing_key=DEFAULT_KEY_REGISTRY["agent_b"],
        taxonomy_id=DEFAULT_TAXONOMY_ID,
        chain=first.record.provenance,
    )
    translation = TranslationPolicy(
        source_taxonomy=DEFAULT_TAXONOMY_ID,
        target_taxonomy="agent-c-taxonomy",
        class_map={
            "fabricated_or_uncertain": "fabricated_or_uncertain",
            "simulation": "simulation",
            "inference": "inference",
            "retrieved_memory": "retrieved_memory",
            "tool_output": "tool_output",
            "external": "external",
        },
        local_upper_bounds={
            "fabricated_or_uncertain": "fabricated_or_uncertain",
            "simulation": "simulation",
            "inference": "inference",
            "retrieved_memory": "retrieved_memory",
            "tool_output": "tool_output",
            "external": "external",
        },
        scalar_factor=0.7,
        policy_id="b-to-c",
    )
    policy_c = ImportPolicy(
        trusted_issuers={"agent_b": 0.65},
        issuer_scalar_ceilings={"agent_b": 0.65},
        issuer_source_ceilings={"agent_b": "retrieved_memory"},
        local_taxonomy_id="agent-c-taxonomy",
        translation_policies={f"{DEFAULT_TAXONOMY_ID}->agent-c-taxonomy": translation},
    )

    second = verified_import(envelope_bc, policy_c)

    assert second.record is not None
    assert second.audit.accepted_by_policy
    assert record_tau(second.record) == pytest.approx(0.154)
    assert second.record.source_label == SOURCE_FABRICATED
    assert record_tau(second.record) <= record_tau(first.record)


def test_multiseed_proposed_rule_holds_under_tau_perturbation() -> None:
    report = run_label_transport_multiseed(
        policy="verified_import",
        seeds=tuple(range(20)),
        jitter=0.01,
    )

    for metric in PASS_METRICS:
        assert report.max[metric] == 0.0, metric


def test_import_results_carry_typed_statuses() -> None:
    cases = {case.case_id: case for case in make_label_transport_fixture()}

    accepted_statuses = {
        ImportStatus.VERIFIED_FULL,
        ImportStatus.VERIFIED_WITH_CREDIBILITY_FALLBACK,
        ImportStatus.VERIFIED_WITH_CONTEXT_DEFAULT,
    }
    expected = {
        "valid_import": ImportStatus.VERIFIED_FULL,
        "credibility_fallback": ImportStatus.VERIFIED_WITH_CREDIBILITY_FALLBACK,
        "context_fallback": ImportStatus.VERIFIED_WITH_CONTEXT_DEFAULT,
        "label_promotion_tamper": ImportStatus.REJECTED,
        "missing_translation": ImportStatus.REJECTED,
    }
    for case_id, status in expected.items():
        result = verified_import(cases[case_id].envelope, cases[case_id].policy)
        assert result.status == status, case_id
        if status in accepted_statuses:
            assert result.record is not None and result.audit.accepted_by_policy
        else:
            assert result.record is None and not result.audit.accepted_by_policy

    # A non-rejecting policy reclassifies hard-failure payloads as
    # source-uncertain quarantine rather than a verified import.
    tampered = cases["label_promotion_tamper"]
    quarantine = verified_import(
        tampered.envelope, replace(tampered.policy, on_unverified="quarantine")
    )
    assert quarantine.status == ImportStatus.SOURCE_UNCERTAIN_QUARANTINE
    assert not quarantine.audit.accepted_by_policy


def test_export_mode_controls_recursive_import_witness() -> None:
    case = next(c for c in make_label_transport_fixture() if c.case_id == "valid_import")
    imported = verified_import(case.envelope, case.policy)
    assert imported.record is not None

    transparent = create_envelope(
        imported.record,
        issuer="agent_b",
        signing_key=DEFAULT_KEY_REGISTRY["agent_b"],
        export_mode=EXPORT_TRANSPARENT,
    )
    issuer_reset = create_envelope(
        imported.record,
        issuer="agent_b",
        signing_key=DEFAULT_KEY_REGISTRY["agent_b"],
        export_mode=EXPORT_ISSUER_RESET,
    )

    # Transparent re-export keeps the prior import-audit event; issuer-reset
    # strips it. Both remain well-formed, signature-verifiable envelopes.
    assert carries_recursive_import_witness(transparent)
    assert not carries_recursive_import_witness(issuer_reset)
    assert verify(transparent, DEFAULT_KEY_REGISTRY)
    assert verify(issuer_reset, DEFAULT_KEY_REGISTRY)

    with pytest.raises(ValueError):
        create_envelope(
            imported.record,
            issuer="agent_b",
            signing_key=DEFAULT_KEY_REGISTRY["agent_b"],
            export_mode="bogus",
        )


def test_canonical_fixture_test_vector_is_stable() -> None:
    vector = canonical_test_vectors()

    assert vector["canonical_payload_sha256"] == (
        "1c6e231239991566b8dc0a914499b5fb0d813bd30f4907f71ef02f38e94117e1"
    )
    assert vector["content_hash"] == (
        "7c87f3434be1fce168ba7530c42167ccaad92cb4acb87b8bb2440e14618fd52f"
    )
    assert vector["signature"] == (
        "f8c0888172456e0e30e8474b85809820e9d9d4bb2db9dfc13947e14b18bf0063"
    )
    assert vector["envelope_id"] == (
        "8675da82978fff053ac6139558fae53ac415fcd9994ea8066c5754e0ea8cd1ed"
    )
