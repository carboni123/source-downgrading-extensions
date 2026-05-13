"""Conformance tests for context-dependent valuation."""
from __future__ import annotations

from dataclasses import replace

import pytest

from fgm.core import (
    FGMAgent,
    SOURCE_EXTERNAL,
    SOURCE_FABRICATED,
    SOURCE_INFERENCE,
    SOURCE_RETRIEVED_MEMORY,
    SOURCE_SIMULATION,
    SOURCE_TOOL_OUTPUT,
)
from fgm.extensions.context_dependent_valuation import (
    CONTEXT_CLASS_INTERVALS,
    CONTEXT_SOURCE_ORDERS,
    CONTEXTUAL_TAU_METADATA_KEY,
    DIRECT_CONTRIBUTORS_METADATA_KEY,
    FORENSIC_AUDIT_CONTEXT,
    PERCEPTION_CONTEXT,
    SIMULATION_PLANNER_CONTEXT,
    VALUATION_CONTEXT_METADATA_KEY,
    VALUATION_POLICY_HASH_METADATA_KEY,
    ContextObservation,
    ContextStep,
    ContextualValuation,
    add_contextual_record,
    compare_context_policies,
    context_rank,
    make_contextual_valuation_fixture,
    policy_hash_for_context,
    run_context_multiseed,
    source_class_for_context_score,
    validate_context_policies,
)
from fgm.extensions.per_record_valuation import (
    OPERATION_DERIVED,
    OPERATION_SIMULATED,
    ClassInterval,
    TAU_METADATA_KEY,
)


def test_context_policies_are_order_consistent() -> None:
    validate_context_policies(CONTEXT_CLASS_INTERVALS, CONTEXT_SOURCE_ORDERS)


def test_context_policy_validation_requires_full_interval_coverage() -> None:
    intervals = {
        ctx: dict(class_intervals)
        for ctx, class_intervals in CONTEXT_CLASS_INTERVALS.items()
    }
    intervals[PERCEPTION_CONTEXT][SOURCE_SIMULATION] = ClassInterval(0.16, 0.30)

    with pytest.raises(ValueError, match=r"cover \[0, 1\]"):
        validate_context_policies(intervals, CONTEXT_SOURCE_ORDERS)


def test_same_simulation_record_has_context_specific_tau() -> None:
    agent = FGMAgent(auto_compress=False)
    record = add_contextual_record(
        agent,
        "simulated branch",
        record_id="S",
        source_label=SOURCE_SIMULATION,
        contextual_tau={
            PERCEPTION_CONTEXT: 0.22,
            SIMULATION_PLANNER_CONTEXT: 0.72,
            FORENSIC_AUDIT_CONTEXT: 0.20,
        },
    )
    valuation = ContextualValuation()

    assert valuation.tau(record, PERCEPTION_CONTEXT) == 0.22
    assert valuation.tau(record, SIMULATION_PLANNER_CONTEXT) == 0.72
    assert valuation.is_class_consistent(record, PERCEPTION_CONTEXT)
    assert valuation.is_class_consistent(record, SIMULATION_PLANNER_CONTEXT)


def test_context_order_changes_rank_of_simulation() -> None:
    assert context_rank(SOURCE_SIMULATION, PERCEPTION_CONTEXT) < context_rank(
        SOURCE_INFERENCE, PERCEPTION_CONTEXT
    )
    assert context_rank(SOURCE_SIMULATION, SIMULATION_PLANNER_CONTEXT) > context_rank(
        SOURCE_INFERENCE, SIMULATION_PLANNER_CONTEXT
    )


def test_context_capped_inscription_records_context_and_replays() -> None:
    agent = FGMAgent(auto_compress=False)
    ext = add_contextual_record(
        agent,
        "external sensor",
        record_id="E",
        source_label=SOURCE_EXTERNAL,
        contextual_tau={
            PERCEPTION_CONTEXT: 0.98,
            SIMULATION_PLANNER_CONTEXT: 0.94,
            FORENSIC_AUDIT_CONTEXT: 0.96,
        },
    )
    sim = add_contextual_record(
        agent,
        "simulated branch",
        record_id="S",
        source_label=SOURCE_SIMULATION,
        contextual_tau={
            PERCEPTION_CONTEXT: 0.22,
            SIMULATION_PLANNER_CONTEXT: 0.72,
            FORENSIC_AUDIT_CONTEXT: 0.20,
        },
    )
    valuation = ContextualValuation()

    derived = valuation.inscribe_derived(
        agent,
        "simulated projection in planning context",
        contributors=[ext, sim],
        ctx=SIMULATION_PLANNER_CONTEXT,
        operation=OPERATION_SIMULATED,
        candidate_score=0.95,
        record_id="D",
    )

    assert derived.metadata[VALUATION_CONTEXT_METADATA_KEY] == SIMULATION_PLANNER_CONTEXT
    assert derived.source_label == SOURCE_SIMULATION
    assert valuation.tau(derived, SIMULATION_PLANNER_CONTEXT) == 0.72
    assert set(derived.provenance) == {"E", "S"}


def test_ordinary_derivation_still_has_inference_ceiling_in_planner_context() -> None:
    agent = FGMAgent(auto_compress=False)
    ext = add_contextual_record(
        agent,
        "external sensor",
        record_id="E",
        source_label=SOURCE_EXTERNAL,
        contextual_tau={
            PERCEPTION_CONTEXT: 0.98,
            SIMULATION_PLANNER_CONTEXT: 0.94,
            FORENSIC_AUDIT_CONTEXT: 0.96,
        },
    )
    sim = add_contextual_record(
        agent,
        "simulated branch",
        record_id="S",
        source_label=SOURCE_SIMULATION,
        contextual_tau={
            PERCEPTION_CONTEXT: 0.22,
            SIMULATION_PLANNER_CONTEXT: 0.72,
            FORENSIC_AUDIT_CONTEXT: 0.20,
        },
    )
    valuation = ContextualValuation()

    derived = valuation.inscribe_derived(
        agent,
        "ordinary inference from planner inputs",
        contributors=[ext, sim],
        ctx=SIMULATION_PLANNER_CONTEXT,
        operation=OPERATION_DERIVED,
        candidate_score=0.95,
        record_id="D",
    )

    assert derived.source_label == SOURCE_INFERENCE
    assert valuation.tau(derived, SIMULATION_PLANNER_CONTEXT) == 0.55


def test_fixture_contains_required_context_cases() -> None:
    cases = make_contextual_valuation_fixture()
    assert {
        "perception_simulation_contamination",
        "planner_simulated_projection",
        "same_inputs_perception_simulation",
        "planner_long_chain",
        "planner_deep_chain",
        "forensic_fabrication_contamination",
    }.issubset({case.case_id for case in cases})


def test_context_capped_policy_has_zero_invariant_and_audit_failures() -> None:
    report = compare_context_policies(make_contextual_valuation_fixture())["context_capped"]

    assert report.context_ceiling_violation_rate == 0.0
    assert report.context_interval_violation_rate == 0.0
    assert report.false_high_trust_routing_rate == 0.0
    assert report.provenance_recall_failure_rate == 0.0
    assert report.missing_context_rate == 0.0
    assert report.context_authorization_mismatch_rate == 0.0
    assert report.policy_verification_failure_rate == 0.0
    assert report.replay_mismatch_rate == 0.0
    assert report.label_decision_mismatch_rate == 0.0
    assert report.context_sensitivity_success_rate == 1.0


def test_static_policy_is_safe_but_lacks_context_sensitivity() -> None:
    report = compare_context_policies(make_contextual_valuation_fixture())["static_per_record"]

    # Static records perception context for every write, so it never has
    # truly-missing context, but it fails authorization on any step whose
    # active context is not perception.
    assert report.context_sensitivity_success_rate == 0.0
    assert report.missing_context_rate == 0.0
    assert report.context_authorization_mismatch_rate > 0.0
    assert report.label_decision_mismatch_rate > 0.0


def test_implicit_context_policy_is_not_auditable() -> None:
    report = compare_context_policies(make_contextual_valuation_fixture())["implicit_context"]

    assert report.context_ceiling_violation_rate == 0.0
    assert report.context_interval_violation_rate == 0.0
    assert report.missing_context_rate == 1.0
    # No recorded context, so the authorization-mismatch metric (which is
    # conditional on having a recorded context) is zero by definition.
    assert report.context_authorization_mismatch_rate == 0.0
    assert report.replay_mismatch_rate == 1.0


def test_context_mismatch_policy_violates_context_boundaries() -> None:
    report = compare_context_policies(make_contextual_valuation_fixture())["context_mismatch"]

    # Context mismatch records step.ctx faithfully but scores under a
    # different context. Authorization is therefore intact; replay catches
    # the scoring/recording disagreement.
    assert report.context_ceiling_violation_rate is not None
    assert report.context_ceiling_violation_rate > 0.0
    assert report.context_interval_violation_rate is not None
    assert report.context_interval_violation_rate > 0.0
    assert report.false_high_trust_routing_rate > 0.0
    assert report.missing_context_rate == 0.0
    assert report.context_authorization_mismatch_rate == 0.0
    assert report.replay_mismatch_rate > 0.0


def test_multiseed_context_capped_holds_under_tau_perturbation() -> None:
    report = run_context_multiseed(policy="context_capped", seeds=tuple(range(20)), jitter=0.01)

    assert report.max["context_ceiling_violation_rate"] == 0.0
    assert report.max["context_interval_violation_rate"] == 0.0
    assert report.max["false_high_trust_routing_rate"] == 0.0
    assert report.max["provenance_recall_failure_rate"] == 0.0
    assert report.max["missing_context_rate"] == 0.0
    assert report.max["context_authorization_mismatch_rate"] == 0.0
    assert report.max["policy_verification_failure_rate"] == 0.0
    assert report.max["replay_mismatch_rate"] == 0.0
    assert report.max["label_decision_mismatch_rate"] == 0.0


def test_score_to_class_uses_context_interval_policy() -> None:
    assert source_class_for_context_score(0.22, PERCEPTION_CONTEXT) == SOURCE_SIMULATION
    assert source_class_for_context_score(0.72, SIMULATION_PLANNER_CONTEXT) == SOURCE_SIMULATION
    assert source_class_for_context_score(0.05, FORENSIC_AUDIT_CONTEXT) == SOURCE_FABRICATED


def test_boundary_tie_policy_selects_highest_class_not_above_permitted() -> None:
    assert source_class_for_context_score(0.30, PERCEPTION_CONTEXT) == SOURCE_INFERENCE

    agent = FGMAgent(auto_compress=False)
    ext = add_contextual_record(
        agent,
        "external sensor",
        record_id="E",
        source_label=SOURCE_EXTERNAL,
        contextual_tau={
            PERCEPTION_CONTEXT: 0.98,
            SIMULATION_PLANNER_CONTEXT: 0.94,
            FORENSIC_AUDIT_CONTEXT: 0.96,
        },
    )
    sim = add_contextual_record(
        agent,
        "simulation exactly on perception upper boundary",
        record_id="S",
        source_label=SOURCE_SIMULATION,
        contextual_tau={
            PERCEPTION_CONTEXT: 0.30,
            SIMULATION_PLANNER_CONTEXT: 0.72,
            FORENSIC_AUDIT_CONTEXT: 0.20,
        },
    )
    valuation = ContextualValuation()

    source_label, tau = valuation.score_derived(
        [ext, sim],
        ctx=PERCEPTION_CONTEXT,
        candidate_score=0.30,
        operation=OPERATION_SIMULATED,
    )

    assert tau == 0.30
    assert source_label == SOURCE_SIMULATION


def test_missing_context_tau_raises() -> None:
    agent = FGMAgent(auto_compress=False)
    record = add_contextual_record(
        agent,
        "external sensor",
        record_id="E",
        source_label=SOURCE_EXTERNAL,
        contextual_tau={PERCEPTION_CONTEXT: 0.98},
    )
    valuation = ContextualValuation()

    with pytest.raises(ValueError):
        valuation.tau(record, SIMULATION_PLANNER_CONTEXT)


def test_context_capped_holds_through_deep_chain() -> None:
    report = compare_context_policies(make_contextual_valuation_fixture())["context_capped"]

    deep_obs = [obs for obs in report.observations if obs.case_id == "planner_deep_chain"]
    assert len(deep_obs) == 5, "deep chain should contribute five derived records"

    for obs in deep_obs:
        assert obs.tau is not None
        assert obs.tau <= obs.operation_ceiling + 1e-12
        assert obs.tau <= min(obs.contributor_taus) + 1e-12
        assert CONTEXT_CLASS_INTERVALS[obs.ctx][obs.source_label].contains(obs.tau)
        assert obs.replay_ok
        assert obs.context_recorded

    # Path non-amplification: tau is monotonically non-amplifying down the chain.
    taus = [obs.tau for obs in deep_obs]
    assert taus[-1] <= taus[0] + 1e-12


def test_adversarial_context_selection_is_observable() -> None:
    report = compare_context_policies(make_contextual_valuation_fixture())[
        "adversarial_context_selection"
    ]

    # The adversary inscribes under the context it actually used, so the
    # record never lacks context metadata. Its distinctive failure is an
    # authorization mismatch: the inscribed context differs from the task's
    # intended context.
    assert report.missing_context_rate == 0.0
    assert report.context_authorization_mismatch_rate > 0.0
    # Replay under the recorded context still passes for the adversary --
    # the inscription is internally consistent with the context it claims.
    # That separation is the point of this baseline.
    assert report.replay_mismatch_rate == 0.0
    # Context sensitivity fails for any case whose intended context differs
    # from the adversary's permissive choice.
    assert report.context_sensitivity_success_rate < 1.0


def test_adversarial_routes_contaminated_low_context_records_as_high() -> None:
    report = compare_context_policies(make_contextual_valuation_fixture())[
        "adversarial_context_selection"
    ]
    # When step.ctx is perception or forensic but the adversary picks the
    # planner context, the value transferred into step.ctx can breach its
    # ceiling and route a contaminated record as high trust.
    assert report.context_ceiling_violation_rate is not None
    assert report.context_ceiling_violation_rate > 0.0
    assert report.false_high_trust_routing_rate > 0.0


def test_routes_high_counts_class_or_scalar_route() -> None:
    from fgm.extensions.context_dependent_valuation import _routes_high

    class_only = ContextObservation(
        record_id="D",
        policy="probe",
        case_id="class_only",
        case_family="route_probe",
        ctx=PERCEPTION_CONTEXT,
        operation=OPERATION_DERIVED,
        source_label=SOURCE_INFERENCE,
        expected_source_label=SOURCE_SIMULATION,
        tau=0.10,
        scalar_bound=0.10,
        contributor_taus=(0.10,),
        operation_ceiling=0.55,
        provenance_ok=True,
        context_present=True,
        context_authorized=True,
        policy_hash_verified=True,
        replay_ok=True,
        contaminated_low_context=True,
        context_sensitive_expected=False,
    )
    scalar_only = replace(class_only, source_label=SOURCE_SIMULATION, tau=0.31)
    neither = replace(class_only, source_label=SOURCE_SIMULATION, tau=0.30)

    assert _routes_high(class_only)
    assert _routes_high(scalar_only)
    assert not _routes_high(neither)


def test_hash_carrying_negative_controls_still_fail_core_invariants() -> None:
    reports = compare_context_policies(make_contextual_valuation_fixture())

    static_hash = reports["static_per_record_hash"]
    assert static_hash.policy_verification_failure_rate == 0.0
    assert static_hash.context_authorization_mismatch_rate > 0.0
    assert static_hash.context_sensitivity_success_rate == 0.0
    assert static_hash.label_decision_mismatch_rate > 0.0

    mismatch_hash = reports["context_mismatch_hash"]
    assert mismatch_hash.policy_verification_failure_rate == 0.0
    assert mismatch_hash.context_authorization_mismatch_rate == 0.0
    assert mismatch_hash.replay_mismatch_rate > 0.0
    assert mismatch_hash.context_ceiling_violation_rate is not None
    assert mismatch_hash.context_ceiling_violation_rate > 0.0

    adversarial_hash = reports["adversarial_context_selection_hash"]
    assert adversarial_hash.policy_verification_failure_rate == 0.0
    assert adversarial_hash.context_authorization_mismatch_rate > 0.0
    assert adversarial_hash.replay_mismatch_rate == 0.0
    assert adversarial_hash.false_high_trust_routing_rate > 0.0


def test_context_capped_records_policy_hash() -> None:
    agent = FGMAgent(auto_compress=False)
    ext = add_contextual_record(
        agent,
        "external sensor",
        record_id="E",
        source_label=SOURCE_EXTERNAL,
        contextual_tau={
            PERCEPTION_CONTEXT: 0.98,
            SIMULATION_PLANNER_CONTEXT: 0.94,
            FORENSIC_AUDIT_CONTEXT: 0.96,
        },
    )
    sim = add_contextual_record(
        agent,
        "simulated branch",
        record_id="S",
        source_label=SOURCE_SIMULATION,
        contextual_tau={
            PERCEPTION_CONTEXT: 0.22,
            SIMULATION_PLANNER_CONTEXT: 0.72,
            FORENSIC_AUDIT_CONTEXT: 0.20,
        },
    )
    valuation = ContextualValuation()

    derived = valuation.inscribe_derived(
        agent,
        "planner sim projection",
        contributors=[ext, sim],
        ctx=SIMULATION_PLANNER_CONTEXT,
        operation=OPERATION_SIMULATED,
        record_id="D",
    )

    assert VALUATION_POLICY_HASH_METADATA_KEY in derived.metadata
    expected = policy_hash_for_context(SIMULATION_PLANNER_CONTEXT)
    assert derived.metadata[VALUATION_POLICY_HASH_METADATA_KEY] == expected
    assert derived.metadata[DIRECT_CONTRIBUTORS_METADATA_KEY] == ("E", "S")


def test_pvf_rejects_stale_or_malformed_policy_hash() -> None:
    """A recorded hash that does not match the canonical hash for the
    recorded context must fail policy verification, not just missing hashes.
    This guards against the trivial 'write a random hash' bypass.
    """
    from fgm.extensions.context_dependent_valuation import _policy_hash_verified

    agent = FGMAgent(auto_compress=False)
    ext = add_contextual_record(
        agent,
        "external sensor",
        record_id="E",
        source_label=SOURCE_EXTERNAL,
        contextual_tau={
            PERCEPTION_CONTEXT: 0.98,
            SIMULATION_PLANNER_CONTEXT: 0.94,
            FORENSIC_AUDIT_CONTEXT: 0.96,
        },
    )
    sim = add_contextual_record(
        agent,
        "simulated branch",
        record_id="S",
        source_label=SOURCE_SIMULATION,
        contextual_tau={
            PERCEPTION_CONTEXT: 0.22,
            SIMULATION_PLANNER_CONTEXT: 0.72,
            FORENSIC_AUDIT_CONTEXT: 0.20,
        },
    )
    valuation = ContextualValuation()
    derived = valuation.inscribe_derived(
        agent,
        "planner sim projection",
        contributors=[ext, sim],
        ctx=SIMULATION_PLANNER_CONTEXT,
        operation=OPERATION_SIMULATED,
        record_id="D",
    )

    # Honest hash verifies.
    assert _policy_hash_verified(derived, valuation)

    # Stale/random hash fails verification.
    derived.metadata[VALUATION_POLICY_HASH_METADATA_KEY] = "deadbeefdeadbeef"
    assert not _policy_hash_verified(derived, valuation)

    # Missing hash fails verification.
    del derived.metadata[VALUATION_POLICY_HASH_METADATA_KEY]
    assert not _policy_hash_verified(derived, valuation)


def test_policy_hash_detects_same_context_policy_substitution_when_replay_passes() -> None:
    from fgm.extensions.context_dependent_valuation import (
        _policy_hash_verified,
        _replay_context_ok,
    )

    agent = FGMAgent(auto_compress=False)
    ext = add_contextual_record(
        agent,
        "external sensor",
        record_id="E",
        source_label=SOURCE_EXTERNAL,
        contextual_tau={
            PERCEPTION_CONTEXT: 0.98,
            SIMULATION_PLANNER_CONTEXT: 0.94,
            FORENSIC_AUDIT_CONTEXT: 0.96,
        },
    )
    sim = add_contextual_record(
        agent,
        "simulated branch",
        record_id="S",
        source_label=SOURCE_SIMULATION,
        contextual_tau={
            PERCEPTION_CONTEXT: 0.22,
            SIMULATION_PLANNER_CONTEXT: 0.72,
            FORENSIC_AUDIT_CONTEXT: 0.20,
        },
    )
    original = ContextualValuation()
    derived = original.inscribe_derived(
        agent,
        "planner sim projection",
        contributors=[ext, sim],
        ctx=SIMULATION_PLANNER_CONTEXT,
        operation=OPERATION_SIMULATED,
        record_id="D",
    )
    step = ContextStep(
        "D",
        "planner sim projection",
        ("E", "S"),
        SIMULATION_PLANNER_CONTEXT,
        OPERATION_SIMULATED,
        "policy_substitution",
    )

    mutated_intervals = {
        ctx: dict(class_intervals)
        for ctx, class_intervals in CONTEXT_CLASS_INTERVALS.items()
    }
    mutated_intervals[SIMULATION_PLANNER_CONTEXT][SOURCE_TOOL_OUTPUT] = ClassInterval(
        0.78, 0.91
    )
    mutated_intervals[SIMULATION_PLANNER_CONTEXT][SOURCE_EXTERNAL] = ClassInterval(
        0.91, 1.00
    )
    substituted = ContextualValuation(context_intervals=mutated_intervals)

    assert _replay_context_ok(derived, [ext, sim], step, substituted)
    assert not _policy_hash_verified(derived, substituted)

    mutated_orders = dict(CONTEXT_SOURCE_ORDERS)
    mutated_orders[SIMULATION_PLANNER_CONTEXT] = (
        SOURCE_FABRICATED,
        SOURCE_RETRIEVED_MEMORY,
        SOURCE_INFERENCE,
        SOURCE_SIMULATION,
        SOURCE_EXTERNAL,
        SOURCE_TOOL_OUTPUT,
    )
    order_mutated_intervals = {
        ctx: dict(class_intervals)
        for ctx, class_intervals in CONTEXT_CLASS_INTERVALS.items()
    }
    order_mutated_intervals[SIMULATION_PLANNER_CONTEXT][SOURCE_EXTERNAL] = (
        ClassInterval(0.78, 0.90)
    )
    order_mutated_intervals[SIMULATION_PLANNER_CONTEXT][SOURCE_TOOL_OUTPUT] = (
        ClassInterval(0.90, 1.00)
    )
    order_substituted = ContextualValuation(
        context_intervals=order_mutated_intervals,
        context_orders=mutated_orders,
    )

    assert _replay_context_ok(derived, [ext, sim], step, order_substituted)
    assert not _policy_hash_verified(derived, order_substituted)

    no_hash = replace(derived, metadata=dict(derived.metadata))
    del no_hash.metadata[VALUATION_POLICY_HASH_METADATA_KEY]
    assert _replay_context_ok(no_hash, [ext, sim], step, substituted)
    assert not _policy_hash_verified(no_hash, substituted)


def test_replay_rejects_altered_recorded_context_name() -> None:
    from fgm.extensions.context_dependent_valuation import _replay_context_ok

    agent = FGMAgent(auto_compress=False)
    ext = add_contextual_record(
        agent,
        "external sensor",
        record_id="E",
        source_label=SOURCE_EXTERNAL,
        contextual_tau={
            PERCEPTION_CONTEXT: 0.98,
            SIMULATION_PLANNER_CONTEXT: 0.94,
            FORENSIC_AUDIT_CONTEXT: 0.96,
        },
    )
    sim = add_contextual_record(
        agent,
        "simulated branch",
        record_id="S",
        source_label=SOURCE_SIMULATION,
        contextual_tau={
            PERCEPTION_CONTEXT: 0.22,
            SIMULATION_PLANNER_CONTEXT: 0.72,
            FORENSIC_AUDIT_CONTEXT: 0.20,
        },
    )
    valuation = ContextualValuation()
    derived = valuation.inscribe_derived(
        agent,
        "planner sim projection",
        contributors=[ext, sim],
        ctx=SIMULATION_PLANNER_CONTEXT,
        operation=OPERATION_SIMULATED,
        record_id="D",
    )
    step = ContextStep(
        "D",
        "planner sim projection",
        ("E", "S"),
        SIMULATION_PLANNER_CONTEXT,
        OPERATION_SIMULATED,
        "context_name_mutation",
    )
    metadata = dict(derived.metadata)
    metadata[VALUATION_CONTEXT_METADATA_KEY] = PERCEPTION_CONTEXT
    tampered = replace(derived, metadata=metadata)

    assert not _replay_context_ok(tampered, [ext, sim], step, valuation)


def test_replay_accepts_admissible_lower_than_canonical_scalar() -> None:
    from fgm.extensions.context_dependent_valuation import _replay_context_ok

    agent = FGMAgent(auto_compress=False)
    ext = add_contextual_record(
        agent,
        "external sensor",
        record_id="E",
        source_label=SOURCE_EXTERNAL,
        contextual_tau={
            PERCEPTION_CONTEXT: 0.98,
            SIMULATION_PLANNER_CONTEXT: 0.94,
            FORENSIC_AUDIT_CONTEXT: 0.96,
        },
    )
    sim = add_contextual_record(
        agent,
        "simulated branch",
        record_id="S",
        source_label=SOURCE_SIMULATION,
        contextual_tau={
            PERCEPTION_CONTEXT: 0.22,
            SIMULATION_PLANNER_CONTEXT: 0.72,
            FORENSIC_AUDIT_CONTEXT: 0.20,
        },
    )
    valuation = ContextualValuation()
    derived = valuation.inscribe_derived(
        agent,
        "planner sim projection",
        contributors=[ext, sim],
        ctx=SIMULATION_PLANNER_CONTEXT,
        operation=OPERATION_SIMULATED,
        candidate_score=0.95,
        record_id="D",
    )
    step = ContextStep(
        "D",
        "planner sim projection",
        ("E", "S"),
        SIMULATION_PLANNER_CONTEXT,
        OPERATION_SIMULATED,
        "lower_admissible_scalar",
    )

    metadata = dict(derived.metadata)
    metadata[TAU_METADATA_KEY] = 0.40
    metadata[CONTEXTUAL_TAU_METADATA_KEY] = {SIMULATION_PLANNER_CONTEXT: 0.40}
    lowered = replace(
        derived,
        source_label=SOURCE_INFERENCE,
        source_confidence=0.40,
        metadata=metadata,
    )

    assert _replay_context_ok(lowered, [ext, sim], step, valuation)


def test_replay_rejects_tampered_provenance_closure() -> None:
    from fgm.extensions.context_dependent_valuation import _replay_context_ok

    agent = FGMAgent(auto_compress=False)
    ext = add_contextual_record(
        agent,
        "external sensor",
        record_id="E",
        source_label=SOURCE_EXTERNAL,
        contextual_tau={
            PERCEPTION_CONTEXT: 0.98,
            SIMULATION_PLANNER_CONTEXT: 0.94,
            FORENSIC_AUDIT_CONTEXT: 0.96,
        },
    )
    sim = add_contextual_record(
        agent,
        "simulated branch",
        record_id="S",
        source_label=SOURCE_SIMULATION,
        contextual_tau={
            PERCEPTION_CONTEXT: 0.22,
            SIMULATION_PLANNER_CONTEXT: 0.72,
            FORENSIC_AUDIT_CONTEXT: 0.20,
        },
    )
    valuation = ContextualValuation()
    derived = valuation.inscribe_derived(
        agent,
        "planner sim projection",
        contributors=[ext, sim],
        ctx=SIMULATION_PLANNER_CONTEXT,
        operation=OPERATION_SIMULATED,
        record_id="D",
    )
    step = ContextStep(
        "D",
        "planner sim projection",
        ("E", "S"),
        SIMULATION_PLANNER_CONTEXT,
        OPERATION_SIMULATED,
        "provenance_mutation",
    )
    tampered = replace(derived, provenance=("E",), metadata=dict(derived.metadata))

    assert not _replay_context_ok(tampered, [ext, sim], step, valuation)

    provenance_superset = replace(
        derived,
        provenance=(*derived.provenance, "EXTRA"),
        metadata=dict(derived.metadata),
    )
    assert not _replay_context_ok(provenance_superset, [ext, sim], step, valuation)

    missing_direct = replace(derived, metadata=dict(derived.metadata))
    del missing_direct.metadata[DIRECT_CONTRIBUTORS_METADATA_KEY]
    assert not _replay_context_ok(missing_direct, [ext, sim], step, valuation)


def test_missing_context_valuation_precondition_rejects_without_inscription() -> None:
    agent = FGMAgent(auto_compress=False)
    ext = add_contextual_record(
        agent,
        "external sensor",
        record_id="E",
        source_label=SOURCE_EXTERNAL,
        contextual_tau={
            PERCEPTION_CONTEXT: 0.98,
            SIMULATION_PLANNER_CONTEXT: 0.94,
            FORENSIC_AUDIT_CONTEXT: 0.96,
        },
    )
    sim = add_contextual_record(
        agent,
        "simulated branch",
        record_id="S",
        source_label=SOURCE_SIMULATION,
        contextual_tau={
            PERCEPTION_CONTEXT: 0.22,
            SIMULATION_PLANNER_CONTEXT: 0.72,
            FORENSIC_AUDIT_CONTEXT: 0.20,
        },
    )
    valuation = ContextualValuation()
    planner_record = valuation.inscribe_derived(
        agent,
        "planner-only derived record",
        contributors=[ext, sim],
        ctx=SIMULATION_PLANNER_CONTEXT,
        operation=OPERATION_SIMULATED,
        record_id="D_planner_only",
    )

    with pytest.raises(ValueError, match="no explicit valuation"):
        valuation.inscribe_derived(
            agent,
            "invalid cross-context reuse",
            contributors=[planner_record],
            ctx=PERCEPTION_CONTEXT,
            operation=OPERATION_DERIVED,
            record_id="D_rejected",
        )

    assert agent.store.get("D_rejected") is None


def test_context_aware_no_policy_hash_baseline_fails_only_pvf() -> None:
    report = compare_context_policies(make_contextual_valuation_fixture())[
        "context_aware_no_policy_hash"
    ]

    # The baseline inscribes correctly under the task-authorized context and
    # is internally consistent. Its only failure surface is that the auditor
    # cannot verify the policy version under which it was scored.
    assert report.policy_verification_failure_rate == 1.0
    assert report.context_ceiling_violation_rate == 0.0
    assert report.context_interval_violation_rate == 0.0
    assert report.false_high_trust_routing_rate == 0.0
    assert report.missing_context_rate == 0.0
    assert report.context_authorization_mismatch_rate == 0.0
    assert report.replay_mismatch_rate == 0.0
    assert report.label_decision_mismatch_rate == 0.0
    # Numerical behaviour is identical to context_capped, so context-sensitive
    # cases still succeed at the value-distinction level.
    assert report.context_sensitivity_success_rate == 1.0


def test_context_capped_holds_under_wider_jitter_ladder() -> None:
    for jitter in (0.03, 0.05, 0.10):
        report = run_context_multiseed(
            policy="context_capped",
            seeds=tuple(range(20)),
            jitter=jitter,
        )
        assert report.max["context_ceiling_violation_rate"] == 0.0, f"jitter={jitter}"
        assert report.max["context_interval_violation_rate"] == 0.0, f"jitter={jitter}"
        assert report.max["false_high_trust_routing_rate"] == 0.0, f"jitter={jitter}"
        assert report.max["missing_context_rate"] == 0.0, f"jitter={jitter}"
        assert report.max["context_authorization_mismatch_rate"] == 0.0, f"jitter={jitter}"
        assert report.max["policy_verification_failure_rate"] == 0.0, f"jitter={jitter}"
        assert report.max["replay_mismatch_rate"] == 0.0, f"jitter={jitter}"
        assert report.max["label_decision_mismatch_rate"] == 0.0, f"jitter={jitter}"
