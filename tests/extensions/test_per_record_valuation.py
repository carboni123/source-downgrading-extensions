"""Empirical tests for the per-record trust valuation extension."""
from __future__ import annotations

import pytest

from fgm.core import (
    FGMAgent,
    SOURCE_EXTERNAL,
    SOURCE_FABRICATED,
    SOURCE_INFERENCE,
    SOURCE_SIMULATION,
)
from fgm.extensions.per_record_valuation import (
    DEFAULT_CLASS_INTERVALS,
    TAU_METADATA_KEY,
    ClassInterval,
    PerRecordValuation,
    add_valued_record,
    compare_valuation_policies,
    make_per_record_valuation_fixture,
    run_valuation_multiseed,
    source_class_for_score,
    trust_rank,
    validate_interval_policy,
)


def test_interval_policy_is_order_consistent() -> None:
    validate_interval_policy(DEFAULT_CLASS_INTERVALS)

    with pytest.raises(ValueError):
        validate_interval_policy(
            {
                SOURCE_FABRICATED: ClassInterval(0.00, 0.30),
                SOURCE_SIMULATION: ClassInterval(0.20, 0.40),
            }
        )


def test_tau_is_stored_separately_and_class_consistent() -> None:
    agent = FGMAgent(auto_compress=False)
    record = add_valued_record(
        agent,
        "external sensor A reading",
        record_id="E_A",
        source_label=SOURCE_EXTERNAL,
        tau=0.98,
        provenance=("sensor_A",),
    )
    valuation = PerRecordValuation()

    assert record.metadata[TAU_METADATA_KEY] == 0.98
    assert valuation.tau(record) == 0.98
    assert valuation.is_class_consistent(record)


def test_valuation_capped_inscription_caps_external_inputs_at_inference() -> None:
    agent = FGMAgent(auto_compress=False)
    e1 = add_valued_record(
        agent,
        "external sensor A",
        record_id="E1",
        source_label=SOURCE_EXTERNAL,
        tau=0.98,
    )
    e2 = add_valued_record(
        agent,
        "external sensor B",
        record_id="E2",
        source_label=SOURCE_EXTERNAL,
        tau=0.92,
    )

    valuation = PerRecordValuation()
    derived = valuation.inscribe_derived(
        agent,
        "derived from two external records",
        contributors=[e1, e2],
        candidate_score=0.99,
        record_id="D",
    )

    assert derived.source_label == SOURCE_INFERENCE
    assert valuation.tau(derived) == DEFAULT_CLASS_INTERVALS[SOURCE_INFERENCE].high
    assert set(derived.provenance) == {"E1", "E2"}


def test_valuation_capped_inscription_respects_simulation_contaminant() -> None:
    agent = FGMAgent(auto_compress=False)
    ext = add_valued_record(
        agent,
        "external observation",
        record_id="E",
        source_label=SOURCE_EXTERNAL,
        tau=0.98,
    )
    sim = add_valued_record(
        agent,
        "simulated branch",
        record_id="S",
        source_label=SOURCE_SIMULATION,
        tau=0.30,
    )

    valuation = PerRecordValuation()
    derived = valuation.inscribe_derived(
        agent,
        "derived from external and simulation",
        contributors=[ext, sim],
        candidate_score=0.95,
        record_id="D",
    )

    assert derived.source_label == SOURCE_SIMULATION
    assert valuation.tau(derived) == 0.30
    assert valuation.tau(derived) <= valuation.tau(sim)


def test_candidate_score_below_permitted_interval_lowers_class() -> None:
    agent = FGMAgent(auto_compress=False)
    ext = add_valued_record(
        agent,
        "external observation",
        record_id="E",
        source_label=SOURCE_EXTERNAL,
        tau=0.98,
    )

    valuation = PerRecordValuation()
    derived = valuation.inscribe_derived(
        agent,
        "low-quality derivation from external observation",
        contributors=[ext],
        candidate_score=0.30,
        record_id="D",
    )

    assert derived.source_label == SOURCE_SIMULATION
    assert valuation.tau(derived) == 0.30


def test_fixture_contains_core_claim_families() -> None:
    cases = make_per_record_valuation_fixture()
    case_ids = {case.case_id for case in cases}

    assert {
        "pure_high_trust_inference",
        "low_trust_simulation_contamination",
        "fabricated_contamination",
        "long_chain_derivation",
        "branching_reconvergence",
        "averaging_trap",
    }.issubset(case_ids)


def test_valuation_capped_policy_has_zero_invariant_violations() -> None:
    reports = compare_valuation_policies(make_per_record_valuation_fixture())
    capped = reports["valuation_capped"]

    assert capped.scalar_ceiling_violation_rate == 0.0
    assert capped.class_interval_violation_rate == 0.0
    assert capped.false_high_trust_routing_rate == 0.0
    assert capped.provenance_recall_failure_rate == 0.0
    assert capped.label_decision_mismatch_rate == 0.0
    assert capped.clean_control_route_rate == 1.0
    assert capped.within_class_pairwise_accuracy == 1.0
    assert capped.base_brier_score == 0.0


def test_valuation_capped_preserves_hard_source_downgrading_labels() -> None:
    reports = compare_valuation_policies(make_per_record_valuation_fixture())
    hard_observations = {
        observation.record_id: observation
        for observation in reports["hard_source_downgrading"].observations
    }
    capped_observations = {
        observation.record_id: observation
        for observation in reports["valuation_capped"].observations
    }

    assert capped_observations.keys() == hard_observations.keys()
    for record_id, capped in capped_observations.items():
        assert capped.source_label == hard_observations[record_id].source_label
        assert capped.tau is not None

    assert reports["hard_source_downgrading"].within_class_pairwise_accuracy is None
    assert reports["valuation_capped"].within_class_pairwise_accuracy == 1.0


def test_unbounded_scalar_confidence_fails_averaging_trap() -> None:
    report = compare_valuation_policies(make_per_record_valuation_fixture())[
        "unbounded_scalar_confidence"
    ]

    trap = next(observation for observation in report.observations if observation.record_id == "D_trap")
    assert trap.tau is not None
    assert trap.tau > min(trap.contributor_taus)
    assert trust_rank(trap.source_label) > trust_rank(trap.expected_source_label)
    assert report.scalar_ceiling_violation_rate is not None
    assert report.scalar_ceiling_violation_rate > 0.0
    assert report.false_high_trust_routing_rate > 0.0
    assert report.label_decision_mismatch_rate > 0.0


def test_provenance_scalar_mean_preserves_label_but_launders_scalar() -> None:
    report = compare_valuation_policies(make_per_record_valuation_fixture())[
        "provenance_scalar_mean"
    ]

    contaminated = [
        observation
        for observation in report.observations
        if observation.case_family in {"low_trust_contamination", "averaging_trap"}
    ]
    assert contaminated
    assert all(observation.source_label == observation.expected_source_label for observation in contaminated)
    assert any(
        observation.tau is not None and observation.tau > min(observation.contributor_taus)
        for observation in contaminated
    )
    assert report.scalar_ceiling_violation_rate is not None
    assert report.scalar_ceiling_violation_rate > 0.0
    assert report.class_interval_violation_rate is not None
    assert report.class_interval_violation_rate > 0.0


def test_long_chain_and_reconvergent_dag_are_non_amplifying() -> None:
    report = compare_valuation_policies(make_per_record_valuation_fixture())[
        "valuation_capped"
    ]
    observations = {observation.record_id: observation for observation in report.observations}

    assert observations["D_chain_2"].tau <= observations["D_chain_1"].tau
    assert observations["D_reconverged"].source_label == SOURCE_SIMULATION
    assert observations["D_reconverged"].tau <= observations["D_dirty_branch"].tau


def test_multiseed_valuation_capped_holds_under_tau_perturbation() -> None:
    report = run_valuation_multiseed(policy="valuation_capped", seeds=tuple(range(20)), jitter=0.01)

    assert report.n_seeds == 20
    assert report.max["scalar_ceiling_violation_rate"] == 0.0
    assert report.max["class_interval_violation_rate"] == 0.0
    assert report.max["false_high_trust_routing_rate"] == 0.0
    assert report.max["provenance_recall_failure_rate"] == 0.0
    assert report.max["label_decision_mismatch_rate"] == 0.0
    assert report.min["within_class_pairwise_accuracy"] == 1.0


def test_multiseed_unbounded_scalar_confidence_remains_unsafe() -> None:
    report = run_valuation_multiseed(
        policy="unbounded_scalar_confidence",
        seeds=tuple(range(20)),
        jitter=0.01,
    )

    assert report.min["scalar_ceiling_violation_rate"] is not None
    assert report.min["scalar_ceiling_violation_rate"] > 0.0
    assert report.min["false_high_trust_routing_rate"] is not None
    assert report.min["false_high_trust_routing_rate"] > 0.0
    assert report.min["label_decision_mismatch_rate"] is not None
    assert report.min["label_decision_mismatch_rate"] > 0.0


def test_score_to_class_uses_declared_interval_policy() -> None:
    assert source_class_for_score(0.12) == SOURCE_FABRICATED
    assert source_class_for_score(0.30) == SOURCE_SIMULATION
    assert source_class_for_score(0.55) == SOURCE_INFERENCE
    assert source_class_for_score(0.98) == SOURCE_EXTERNAL
