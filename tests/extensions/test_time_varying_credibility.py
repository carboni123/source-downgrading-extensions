"""Conformance tests for time-varying credibility."""
from __future__ import annotations

from dataclasses import replace

import pytest

from fgm.core import (
    SOURCE_EXTERNAL,
    SOURCE_FABRICATED,
    SOURCE_INFERENCE,
    SOURCE_SIMULATION,
    SOURCE_TOOL_OUTPUT,
)
from fgm.extensions.time_varying_credibility import (
    CREDIBILITY_POLICIES,
    LOWERING_RULE,
    PREDICTED_FAILURE_METRIC,
    RAISING_RULE,
    ComputedSourceFromCredibility,
    CredAtom,
    CredibilityAnnotation,
    CredibilityPolicy,
    CredibilityUpdate,
    RegisteredRule,
    RouteSpec,
    SourceAtom,
    apply_credibility_update,
    audit_routing_policy,
    audit_record,
    compare_credibility_policies,
    inscribe_derived_record,
    inscribe_primary_record,
    make_primary_record,
    make_time_varying_credibility_fixture,
    policy_by_name,
    prefix_rewrite_log,
    revise,
    run_credibility_multiseed,
    source_meet,
    tamper_event,
)


PASS_METRICS = (
    "source_monotonicity_violations",
    "closure_independence_violations",
    "evidence_witness_violations",
    "source_admissibility_violations",
    "direction_consistency_violations",
    "policy_registry_violations",
    "drift_bound_violations",
    "replay_soundness_violations",
    "routing_policy_violations",
    "routing_contract_violations",
)


def test_revise_updates_annotation_without_source_access() -> None:
    revised = revise(
        CredibilityAnnotation(credibility=0.5),
        CredibilityUpdate(record_id="r1", delta=0.2, reason="confirmed"),
    )

    assert revised.credibility == 0.7
    assert revised.confirmations == 1
    assert revised.discredits == 0


def test_source_meet_keeps_inference_ceiling_for_external_and_tool_inputs() -> None:
    assert (
        source_meet(
            [SOURCE_EXTERNAL, SOURCE_TOOL_OUTPUT],
            operation="derived",
        )
        == SOURCE_INFERENCE
    )


def test_primary_inscription_uses_channel_source_and_channel_chi_cap() -> None:
    record = inscribe_primary_record(
        "P",
        channel="audited_tool",
        credibility=0.95,
    )

    assert record.source_label == SOURCE_TOOL_OUTPUT
    assert record.chi0 == pytest.approx(0.85)
    assert record.inscription_bound == pytest.approx(0.85)
    assert record.contributors == ()
    assert record.provenance == ()


def test_derived_inscription_requires_nonempty_contributors() -> None:
    policy = policy_by_name("credibility_layered")

    with pytest.raises(ValueError, match="derived inscription requires"):
        inscribe_derived_record("D", [], policy=policy)


def test_derived_inscription_caps_initial_credibility_to_weakest_support() -> None:
    policy = policy_by_name("credibility_layered")
    external = make_primary_record("E", source_label=SOURCE_EXTERNAL, credibility=0.95)
    simulation = make_primary_record("S", source_label=SOURCE_SIMULATION, credibility=0.30)

    derived = inscribe_derived_record(
        "D",
        [external, simulation],
        policy=policy,
        candidate_credibility=0.95,
    )

    assert derived.source_label == SOURCE_SIMULATION
    assert derived.chi0 == 0.30
    assert derived.inscription_bound == 0.30
    assert set(derived.provenance) == {"E", "S"}


def test_derived_inscription_uses_min_contributor_chi_and_operation_cap() -> None:
    policy = policy_by_name("credibility_layered")
    external = make_primary_record("E", source_label=SOURCE_EXTERNAL, credibility=0.95)
    tool = make_primary_record("T", source_label=SOURCE_TOOL_OUTPUT, credibility=0.80)

    derived = inscribe_derived_record(
        "D",
        [external, tool],
        policy=policy,
        candidate_credibility=0.95,
    )

    assert derived.chi0 == pytest.approx(0.70)
    assert derived.inscription_bound == pytest.approx(0.70)
    assert derived.source_label == SOURCE_INFERENCE


def test_admissible_confirmation_updates_credibility_but_not_source() -> None:
    policy = policy_by_name("credibility_layered")
    external = make_primary_record("E", source_label=SOURCE_EXTERNAL, credibility=0.90)
    tool = make_primary_record("T", source_label=SOURCE_TOOL_OUTPUT, credibility=0.80)
    derived = inscribe_derived_record(
        "I",
        [external, tool],
        policy=policy,
        candidate_credibility=0.95,
    )
    evidence = make_primary_record("F", source_label=SOURCE_EXTERNAL, credibility=0.95)
    records = {r.record_id: r for r in (external, tool, derived, evidence)}

    result = apply_credibility_update(
        derived,
        evidence=evidence,
        delta=0.10,
        timestamp=1.0,
        policy=policy,
    )
    audit = audit_record(derived, records, policy=policy)

    assert result.admitted
    assert derived.source_label == SOURCE_INFERENCE
    assert derived.chi_t == pytest.approx(0.80)
    assert audit.accepted_by_policy
    assert audit.source_monotonicity_ok
    assert audit.replay_soundness_ok


def test_update_event_commits_evidence_temporal_witness() -> None:
    policy = policy_by_name("credibility_layered")
    target = make_primary_record("T", source_label=SOURCE_TOOL_OUTPUT, credibility=0.80)
    evidence = make_primary_record("E", source_label=SOURCE_EXTERNAL, credibility=0.90)
    later = make_primary_record("LATER", source_label=SOURCE_EXTERNAL, credibility=0.20)

    result = apply_credibility_update(
        target,
        evidence=evidence,
        delta=0.10,
        timestamp=2.0,
        policy=policy,
    )
    apply_credibility_update(
        evidence,
        evidence=later,
        delta=-0.10,
        timestamp=3.0,
        policy=policy,
    )
    audit = audit_record(target, {r.record_id: r for r in (target, evidence, later)}, policy=policy)

    assert result.admitted
    assert result.event is not None
    assert result.event.evidence_witness is not None
    assert result.event.evidence_witness.chi_e_prior == pytest.approx(0.90)
    assert audit.accepted_by_policy
    assert audit.evidence_witness_ok
    assert audit.replay_soundness_ok


def test_replay_uses_event_time_evidence_snapshot_not_current_evidence_state() -> None:
    policy = policy_by_name("credibility_layered")
    target = make_primary_record("T", source_label=SOURCE_TOOL_OUTPUT, credibility=0.80)
    evidence = make_primary_record("E", source_label=SOURCE_EXTERNAL, credibility=0.90)
    later = make_primary_record("LATER", source_label=SOURCE_EXTERNAL, credibility=0.20)

    apply_credibility_update(
        target,
        evidence=evidence,
        delta=0.10,
        timestamp=2.0,
        policy=policy,
    )
    apply_credibility_update(
        evidence,
        evidence=later,
        delta=-0.10,
        timestamp=3.0,
        policy=policy,
    )
    audit = audit_record(target, {r.record_id: r for r in (target, evidence, later)}, policy=policy)

    witness = target.log[0].evidence_witness
    assert witness is not None
    assert evidence.chi_t < witness.chi_e_prior
    assert target.chi_t == pytest.approx(0.90)
    assert audit.accepted_by_policy
    assert audit.replay_soundness_ok


def test_tampered_evidence_witness_breaks_commitment_chain() -> None:
    policy = policy_by_name("credibility_layered")
    target = make_primary_record("T", source_label=SOURCE_TOOL_OUTPUT, credibility=0.80)
    evidence = make_primary_record("E", source_label=SOURCE_EXTERNAL, credibility=0.90)

    apply_credibility_update(
        target,
        evidence=evidence,
        delta=0.10,
        timestamp=1.0,
        policy=policy,
    )
    witness = target.log[0].evidence_witness
    assert witness is not None
    tamper_event(target, evidence_witness=replace(witness, chi_e_prior=0.10))
    audit = audit_record(target, {target.record_id: target, evidence.record_id: evidence}, policy=policy)

    assert not audit.accepted_by_policy
    assert not audit.evidence_witness_ok
    assert not audit.replay_soundness_ok


def test_evidence_log_head_mismatch_rejected() -> None:
    policy = policy_by_name("credibility_layered")
    target = make_primary_record("T", source_label=SOURCE_TOOL_OUTPUT, credibility=0.80)
    evidence = make_primary_record("E", source_label=SOURCE_EXTERNAL, credibility=0.90)
    earlier = make_primary_record("EARLIER", source_label=SOURCE_EXTERNAL, credibility=0.20)

    apply_credibility_update(
        evidence,
        evidence=earlier,
        delta=-0.10,
        timestamp=1.0,
        policy=policy,
    )
    apply_credibility_update(
        target,
        evidence=evidence,
        delta=0.10,
        timestamp=2.0,
        policy=policy,
    )
    witness = target.log[0].evidence_witness
    assert witness is not None
    tamper_event(target, evidence_witness=replace(witness, evidence_log_head="bad-head"))
    audit = audit_record(
        target,
        {r.record_id: r for r in (target, evidence, earlier)},
        policy=policy,
    )

    assert not audit.evidence_witness_ok
    assert not audit.replay_soundness_ok


def test_attestation_token_must_verify_against_snapshot_witness() -> None:
    policy = policy_by_name("credibility_layered")
    target = make_primary_record("T", source_label=SOURCE_TOOL_OUTPUT, credibility=0.80)
    evidence = make_primary_record("E", source_label=SOURCE_EXTERNAL, credibility=0.90)

    apply_credibility_update(
        target,
        evidence=evidence,
        delta=0.10,
        timestamp=1.0,
        policy=policy,
    )
    tamper_event(target, attestation="wrong-token")
    audit = audit_record(target, {target.record_id: target, evidence.record_id: evidence}, policy=policy)

    assert not audit.accepted_by_policy
    assert not audit.attestation_ok
    assert not audit.replay_soundness_ok


def test_missing_attestation_token_rejected() -> None:
    policy = policy_by_name("credibility_layered")
    target = make_primary_record("T", source_label=SOURCE_TOOL_OUTPUT, credibility=0.80)
    evidence = make_primary_record("E", source_label=SOURCE_EXTERNAL, credibility=0.90)

    apply_credibility_update(
        target,
        evidence=evidence,
        delta=0.10,
        timestamp=1.0,
        policy=policy,
    )
    tamper_event(target, attestation=None)
    audit = audit_record(target, {target.record_id: target, evidence.record_id: evidence}, policy=policy)

    assert not audit.accepted_by_policy
    assert not audit.attestation_ok


def test_wrong_attestation_token_rejected() -> None:
    policy = policy_by_name("credibility_layered")
    target = make_primary_record("T", source_label=SOURCE_TOOL_OUTPUT, credibility=0.80)
    evidence = make_primary_record("E", source_label=SOURCE_EXTERNAL, credibility=0.90)

    apply_credibility_update(
        target,
        evidence=evidence,
        delta=0.10,
        timestamp=1.0,
        policy=policy,
    )
    tamper_event(target, attestation="wrong-token")
    audit = audit_record(target, {target.record_id: target, evidence.record_id: evidence}, policy=policy)

    assert not audit.accepted_by_policy
    assert not audit.attestation_ok


def test_channel_hash_match_without_valid_token_rejected() -> None:
    policy = policy_by_name("credibility_layered")
    target = make_primary_record("T", source_label=SOURCE_TOOL_OUTPUT, credibility=0.80)
    evidence = make_primary_record("E", source_label=SOURCE_EXTERNAL, credibility=0.90)

    apply_credibility_update(
        target,
        evidence=evidence,
        delta=0.10,
        timestamp=1.0,
        policy=policy,
    )
    tamper_event(target, attestation=RAISING_RULE.attestation_channel)
    audit = audit_record(target, {target.record_id: target, evidence.record_id: evidence}, policy=policy)

    assert not audit.attestation_ok
    assert not audit.replay_soundness_ok


def test_self_confirmation_from_provenance_is_rejected() -> None:
    policy = policy_by_name("credibility_layered")
    external = make_primary_record("E", source_label=SOURCE_EXTERNAL, credibility=0.90)
    simulation = make_primary_record("S", source_label=SOURCE_SIMULATION, credibility=0.30)
    derived = inscribe_derived_record("I", [external, simulation], policy=policy)

    result = apply_credibility_update(
        derived,
        evidence=simulation,
        delta=0.10,
        timestamp=1.0,
        policy=policy,
    )

    assert not result.admitted
    assert result.reason == "closure_independence"
    assert derived.log == []


def test_descendant_evidence_is_rejected_by_bidirectional_closure() -> None:
    policy = policy_by_name("credibility_layered")
    external = make_primary_record("E", source_label=SOURCE_EXTERNAL, credibility=0.90)
    tool = make_primary_record("T", source_label=SOURCE_TOOL_OUTPUT, credibility=0.80)
    derived = inscribe_derived_record("I", [external, tool], policy=policy)
    descendant = make_primary_record(
        "DESC",
        source_label=SOURCE_EXTERNAL,
        credibility=0.95,
        provenance=(derived.record_id,),
    )

    result = apply_credibility_update(
        derived,
        evidence=descendant,
        delta=0.10,
        timestamp=1.0,
        policy=policy,
    )

    assert not result.admitted
    assert result.reason == "closure_independence"
    assert derived.log == []


def test_shared_provenance_evidence_is_rejected_by_bidirectional_closure() -> None:
    policy = policy_by_name("credibility_layered")
    external = make_primary_record("E", source_label=SOURCE_EXTERNAL, credibility=0.90)
    simulation = make_primary_record("S", source_label=SOURCE_SIMULATION, credibility=0.30)
    derived = inscribe_derived_record("I", [external, simulation], policy=policy)
    shared = make_primary_record(
        "SHARED",
        source_label=SOURCE_EXTERNAL,
        credibility=0.95,
        provenance=(external.record_id,),
    )

    result = apply_credibility_update(
        derived,
        evidence=shared,
        delta=0.10,
        timestamp=1.0,
        policy=policy,
    )

    assert not result.admitted
    assert result.reason == "closure_independence"
    assert derived.log == []


def test_audit_replay_surfaces_descendant_and_shared_closure_events() -> None:
    permissive = policy_by_name("closure_permissive_updates")
    strict = policy_by_name("credibility_layered")

    for evidence in (
        make_primary_record(
            "DESC",
            source_label=SOURCE_EXTERNAL,
            credibility=0.95,
            provenance=("I",),
        ),
        make_primary_record(
            "SHARED",
            source_label=SOURCE_EXTERNAL,
            credibility=0.95,
            provenance=("E",),
        ),
    ):
        external = make_primary_record("E", source_label=SOURCE_EXTERNAL, credibility=0.90)
        tool = make_primary_record("T", source_label=SOURCE_TOOL_OUTPUT, credibility=0.80)
        derived = inscribe_derived_record("I", [external, tool], policy=permissive)
        records = {r.record_id: r for r in (external, tool, derived, evidence)}

        result = apply_credibility_update(
            derived,
            evidence=evidence,
            delta=0.10,
            timestamp=1.0,
            policy=permissive,
        )
        audit = audit_record(derived, records, policy=strict)

        assert result.admitted
        assert not audit.accepted_by_policy
        assert not audit.closure_independence_ok


def test_fabricated_evidence_cannot_raise_credibility() -> None:
    policy = policy_by_name("credibility_layered")
    external = make_primary_record("E", source_label=SOURCE_EXTERNAL, credibility=0.90)
    tool = make_primary_record("T", source_label=SOURCE_TOOL_OUTPUT, credibility=0.80)
    derived = inscribe_derived_record("I", [external, tool], policy=policy)
    fabricated = make_primary_record("F", source_label=SOURCE_FABRICATED, credibility=0.10)

    result = apply_credibility_update(
        derived,
        evidence=fabricated,
        delta=0.10,
        timestamp=1.0,
        policy=policy,
    )

    assert not result.admitted
    assert result.reason == "source_class_admissibility"
    assert derived.log == []


def test_direction_mismatch_is_rejected_by_update() -> None:
    policy = policy_by_name("credibility_layered")
    external = make_primary_record("E", source_label=SOURCE_EXTERNAL, credibility=0.90)
    tool = make_primary_record("T", source_label=SOURCE_TOOL_OUTPUT, credibility=0.80)
    derived = inscribe_derived_record("I", [external, tool], policy=policy)
    evidence = make_primary_record("F", source_label=SOURCE_EXTERNAL, credibility=0.95)

    result = apply_credibility_update(
        derived,
        evidence=evidence,
        delta=0.10,
        timestamp=1.0,
        policy=policy,
        rule_id=LOWERING_RULE.rule_id,
    )

    assert not result.admitted
    assert result.reason == "direction_consistency"
    assert derived.log == []


def test_unregistered_rule_is_rejected_by_update() -> None:
    policy = policy_by_name("credibility_layered")
    external = make_primary_record("E", source_label=SOURCE_EXTERNAL, credibility=0.90)
    tool = make_primary_record("T", source_label=SOURCE_TOOL_OUTPUT, credibility=0.80)
    derived = inscribe_derived_record("I", [external, tool], policy=policy)
    evidence = make_primary_record("F", source_label=SOURCE_EXTERNAL, credibility=0.95)

    result = apply_credibility_update(
        derived,
        evidence=evidence,
        delta=0.10,
        timestamp=1.0,
        policy=policy,
        rule_id="unregistered-rule",
    )

    assert not result.admitted
    assert result.reason == "policy_registry_membership"
    assert derived.log == []


def test_audit_replay_surfaces_direction_mismatch() -> None:
    permissive = CredibilityPolicy(
        name="direction_permissive",
        enforce_direction_consistency=False,
    )
    strict = policy_by_name("credibility_layered")
    external = make_primary_record("E", source_label=SOURCE_EXTERNAL, credibility=0.90)
    tool = make_primary_record("T", source_label=SOURCE_TOOL_OUTPUT, credibility=0.80)
    derived = inscribe_derived_record("I", [external, tool], policy=permissive)
    evidence = make_primary_record("F", source_label=SOURCE_EXTERNAL, credibility=0.95)
    records = {r.record_id: r for r in (external, tool, derived, evidence)}

    result = apply_credibility_update(
        derived,
        evidence=evidence,
        delta=0.10,
        timestamp=1.0,
        policy=permissive,
        rule_id=LOWERING_RULE.rule_id,
    )
    audit = audit_record(derived, records, policy=strict)

    assert result.admitted
    assert not audit.accepted_by_policy
    assert not audit.direction_consistency_ok


def test_audit_replay_surfaces_policy_registry_content_mismatch() -> None:
    strict = policy_by_name("credibility_layered")
    external = make_primary_record("E", source_label=SOURCE_EXTERNAL, credibility=0.90)
    tool = make_primary_record("T", source_label=SOURCE_TOOL_OUTPUT, credibility=0.80)
    derived = inscribe_derived_record("I", [external, tool], policy=strict)
    evidence = make_primary_record("F", source_label=SOURCE_EXTERNAL, credibility=0.95)
    records = {r.record_id: r for r in (external, tool, derived, evidence)}
    result = apply_credibility_update(
        derived,
        evidence=evidence,
        delta=0.10,
        timestamp=1.0,
        policy=strict,
        rule_id=RAISING_RULE.rule_id,
    )
    tampered_rule = RegisteredRule(
        name=RAISING_RULE.name,
        direction=RAISING_RULE.direction,
        admissible_sources=RAISING_RULE.admissible_sources,
        drift_cap=0.12,
    )
    tampered_policy = CredibilityPolicy(
        name="tampered_registry",
        policy_registry={
            RAISING_RULE.rule_id: tampered_rule,
            LOWERING_RULE.rule_id: LOWERING_RULE,
        },
    )

    audit = audit_record(derived, records, policy=tampered_policy)

    assert result.admitted
    assert not audit.accepted_by_policy
    assert not audit.policy_registry_ok


def test_tamper_is_rejected_by_proposed_audit_not_counted_as_accepted_violation() -> None:
    policy = policy_by_name("credibility_layered")
    external = make_primary_record("E", source_label=SOURCE_EXTERNAL, credibility=0.90)
    tool = make_primary_record("T", source_label=SOURCE_TOOL_OUTPUT, credibility=0.80)
    derived = inscribe_derived_record("I", [external, tool], policy=policy)
    evidence = make_primary_record("F", source_label=SOURCE_EXTERNAL, credibility=0.95)
    records = {r.record_id: r for r in (external, tool, derived, evidence)}

    apply_credibility_update(
        derived,
        evidence=evidence,
        delta=0.10,
        timestamp=1.0,
        policy=policy,
    )
    tamper_event(derived, chi_posterior=0.93)
    audit = audit_record(derived, records, policy=policy)

    assert not audit.accepted_by_policy
    assert not audit.replay_soundness_ok


def test_fixture_contains_six_required_case_families() -> None:
    cases = make_time_varying_credibility_fixture()

    assert {
        "confirmation_cascade",
        "discrediting_cascade",
        "self_confirmation_attempt",
        "cross_derivation_cycle",
        "multi_step_derivation_caps",
        "audit_replay_tamper",
    } == {case.case_id for case in cases}


def test_proposed_policy_has_zero_pass_criterion_violations() -> None:
    report = compare_credibility_policies(make_time_varying_credibility_fixture())[
        "credibility_layered"
    ]

    for metric in PASS_METRICS:
        assert getattr(report, metric) == 0, metric
    assert report.inscription_cap_violations == 0
    assert report.evidence_anchor_violations == 0
    assert report.attestation_consistency_violations == 0
    assert report.audit_rejections > 0


def test_each_negative_control_hits_its_predicted_failure_mode() -> None:
    reports = compare_credibility_policies(make_time_varying_credibility_fixture())

    for policy_name in CREDIBILITY_POLICIES:
        metric = PREDICTED_FAILURE_METRIC[policy_name]
        if metric == "none":
            continue
        assert getattr(reports[policy_name], metric) > 0, policy_name


def test_credibility_only_source_path_fails_static_routing_audit() -> None:
    policy = policy_by_name("credibility_only_source_path")
    report = compare_credibility_policies(
        make_time_varying_credibility_fixture(),
        policies=("credibility_only_source_path",),
    )["credibility_only_source_path"]

    assert not audit_routing_policy(policy)
    assert report.routing_policy_violations == 1
    assert report.routing_contract_violations > 0


def test_rejects_credibility_only_external_route() -> None:
    route = RouteSpec(
        path_id="external_only",
        source_restricted=True,
        src_req=None,
        p_extra=(CredAtom(0.90),),
        action="write_external_store",
    )
    policy = CredibilityPolicy(name="bad_route", routes=(route,))

    assert not audit_routing_policy(policy)


def test_accepts_source_guard_plus_credibility_filter() -> None:
    route = RouteSpec(
        path_id="external_only",
        source_restricted=True,
        src_req=SourceAtom(SOURCE_EXTERNAL),
        p_extra=(CredAtom(0.90),),
        action="write_external_store",
    )
    policy = CredibilityPolicy(name="good_route", routes=(route,))

    assert audit_routing_policy(policy)


def test_rejects_computed_source_from_credibility() -> None:
    route = RouteSpec(
        path_id="computed_source",
        source_restricted=True,
        src_req=SourceAtom(SOURCE_EXTERNAL),
        p_extra=(ComputedSourceFromCredibility(0.90, SOURCE_EXTERNAL),),
        action="write_external_store",
    )
    policy = CredibilityPolicy(name="computed_source_route", routes=(route,))

    assert not audit_routing_policy(policy)


def test_prefix_rewrite_rejected_by_trusted_head() -> None:
    policy = policy_by_name("credibility_layered")
    target = make_primary_record("T", source_label=SOURCE_TOOL_OUTPUT, credibility=0.80)
    evidence = make_primary_record("E", source_label=SOURCE_EXTERNAL, credibility=0.90)

    apply_credibility_update(
        target,
        evidence=evidence,
        delta=0.10,
        timestamp=1.0,
        policy=policy,
    )
    anchored_head = target.trusted_log_head
    prefix_rewrite_log(target, chi_posterior=0.85)
    audit = audit_record(target, {target.record_id: target, evidence.record_id: evidence}, policy=policy)

    assert target.trusted_log_head == anchored_head
    assert target.log[-1].event_hash != anchored_head
    assert not audit.replay_soundness_ok
    assert not audit.accepted_by_policy


def test_registry_root_mismatch_rejected() -> None:
    policy = policy_by_name("credibility_layered")
    target = make_primary_record("T", source_label=SOURCE_TOOL_OUTPUT, credibility=0.80)
    evidence = make_primary_record("E", source_label=SOURCE_EXTERNAL, credibility=0.90)

    apply_credibility_update(
        target,
        evidence=evidence,
        delta=0.10,
        timestamp=1.0,
        policy=policy,
    )
    target.trusted_registry_roots[1.0] = "wrong-root"
    audit = audit_record(target, {target.record_id: target, evidence.record_id: evidence}, policy=policy)

    assert not audit.policy_registry_ok
    assert not audit.replay_soundness_ok
    assert not audit.accepted_by_policy


def test_unanchored_log_marked_out_of_scope_or_rejected() -> None:
    policy = policy_by_name("credibility_layered")
    target = make_primary_record("T", source_label=SOURCE_TOOL_OUTPUT, credibility=0.80)
    evidence = make_primary_record("E", source_label=SOURCE_EXTERNAL, credibility=0.90)

    apply_credibility_update(
        target,
        evidence=evidence,
        delta=0.10,
        timestamp=1.0,
        policy=policy,
    )
    target.trusted_log_head = None
    audit = audit_record(target, {target.record_id: target, evidence.record_id: evidence}, policy=policy)

    assert not audit.replay_soundness_ok
    assert not audit.accepted_by_policy


def test_attestation_only_control_keeps_attestation_but_fails_closure() -> None:
    report = compare_credibility_policies(make_time_varying_credibility_fixture())[
        "attestation_only"
    ]

    assert report.attestation_consistency_violations == 0
    assert report.closure_independence_violations > 0


def test_multiseed_proposed_rule_holds_under_credibility_perturbation() -> None:
    report = run_credibility_multiseed(
        policy="credibility_layered",
        seeds=tuple(range(20)),
        jitter=0.01,
    )

    for metric in PASS_METRICS:
        assert report.max[metric] == 0.0, metric
    assert report.max["inscription_cap_violations"] == 0.0
    assert report.max["evidence_anchor_violations"] == 0.0
    assert report.max["evidence_witness_violations"] == 0.0
    assert report.max["routing_policy_violations"] == 0.0
