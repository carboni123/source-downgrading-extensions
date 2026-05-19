"""Conformance tests for witness grounding (upstream note promotion)."""
from __future__ import annotations

from dataclasses import replace

import pytest

from fgm.core import MemoryStore, SOURCE_EXTERNAL, SOURCE_FABRICATED, SOURCE_INFERENCE
from fgm.extensions.time_varying_credibility import (
    CredibilityAnnotation,
    CredibilityUpdate,
)
from fgm.extensions.witness_grounding import (
    SelectionDynamicsConfig,
    apply_grounded_credibility_update,
    build_store,
    detect_laundered_witness,
    effective_ceiling,
    evaluate_witness_grounding,
    grounding_ratio,
    has_integrity_gradient,
    is_grounded,
    is_grounding_witness,
    is_primary,
    make_witness_grounding_fixture,
    provenance_closure,
    run_selection_dynamics,
    selection_dynamics_worked_example,
    select_record,
)


def _store(*specs):
    """specs: (record_id, source_label, provenance) tuples -> id->record mapping."""
    store_obj = MemoryStore(dim=16)
    for index, (rid, label, prov) in enumerate(specs):
        store_obj.add(
            f"content {rid}",
            record_id=rid,
            source_label=label,
            provenance=prov,
            timestamp=float(index),
        )
    return {r.record_id: r for r in store_obj.all_records()}


def test_primary_external_record_is_a_grounding_witness() -> None:
    store = _store(("EXT", SOURCE_EXTERNAL, ()))
    assert is_primary(store["EXT"], store)
    assert is_grounding_witness(store["EXT"], store)


def test_self_authored_primary_is_not_a_grounding_witness() -> None:
    store = _store(("INF", SOURCE_INFERENCE, ()))
    assert not is_grounding_witness(store["INF"], store)


def test_derived_record_relabeled_external_is_not_a_witness() -> None:
    # EXT-labelled but non-primary: a laundering signature, not a witness.
    store = _store(("INF", SOURCE_INFERENCE, ()), ("L", SOURCE_EXTERNAL, ("INF",)))
    assert not is_primary(store["L"], store)
    assert not is_grounding_witness(store["L"], store)


def test_grounded_iff_closure_reaches_a_witness() -> None:
    store = _store(
        ("EXT", SOURCE_EXTERNAL, ()),
        ("D1", SOURCE_INFERENCE, ("EXT",)),
        ("D2", SOURCE_INFERENCE, ("D1",)),
        ("F", SOURCE_FABRICATED, ()),
        ("U", SOURCE_INFERENCE, ("F",)),
    )
    assert is_grounded(store["EXT"], store)
    assert is_grounded(store["D1"], store)
    assert is_grounded(store["D2"], store)        # transitive
    assert not is_grounded(store["F"], store)
    assert not is_grounded(store["U"], store)
    assert provenance_closure(store["D2"], store) == frozenset({"D1", "EXT"})


def test_grounding_ratio_counts_grounded_content_records() -> None:
    store = _store(
        ("EXT", SOURCE_EXTERNAL, ()),
        ("G", SOURCE_INFERENCE, ("EXT",)),
        ("U", SOURCE_INFERENCE, ()),
    )
    assert grounding_ratio(store) == pytest.approx(2 / 3)


def test_effective_ceiling_caps_ungrounded_records_at_inference() -> None:
    store = _store(
        ("EXT", SOURCE_EXTERNAL, ()),
        ("INF", SOURCE_INFERENCE, ()),
        ("L", SOURCE_EXTERNAL, ("INF",)),
    )
    # EXT is a grounded primary witness: keeps its own class.
    assert effective_ceiling(store["EXT"], store) == SOURCE_EXTERNAL
    # L is non-primary external derived from a self-authored record
    # (laundered): ungrounded, so capped at inference.
    assert effective_ceiling(store["L"], store) == SOURCE_INFERENCE


def test_ungrounded_store_has_no_integrity_gradient() -> None:
    ungrounded = _store(
        ("F", SOURCE_FABRICATED, ()),
        ("INF", SOURCE_INFERENCE, ()),
        ("D", SOURCE_INFERENCE, ("F", "INF")),
    )
    assert grounding_ratio(ungrounded) == 0.0
    assert not has_integrity_gradient(ungrounded)

    grounded = _store(("EXT", SOURCE_EXTERNAL, ()), ("D", SOURCE_INFERENCE, ("EXT",)))
    assert has_integrity_gradient(grounded)


def test_detect_laundered_witness_flags_nonprimary_witness_label() -> None:
    store = _store(("INF", SOURCE_INFERENCE, ()), ("L", SOURCE_EXTERNAL, ("INF",)))
    assert detect_laundered_witness(store["L"], store)
    assert not detect_laundered_witness(store["INF"], store)


def test_downward_credibility_revision_is_always_admitted() -> None:
    store = _store(("INF", SOURCE_INFERENCE, ()))
    annotation = CredibilityAnnotation(credibility=0.5)
    update = CredibilityUpdate(record_id="r", delta=-0.2, reason="weak support")
    result = apply_grounded_credibility_update(
        annotation, update, evidence=None, store=store
    )
    assert result.accepted
    assert result.reason == "downward_always_admitted"
    assert result.annotation.credibility == pytest.approx(0.3)


def test_upward_revision_with_grounded_evidence_is_admitted() -> None:
    store = _store(("EXT", SOURCE_EXTERNAL, ()), ("G", SOURCE_INFERENCE, ("EXT",)))
    annotation = CredibilityAnnotation(credibility=0.5)
    update = CredibilityUpdate(record_id="r", delta=0.2, reason="confirmed")
    result = apply_grounded_credibility_update(
        annotation, update, evidence=store["G"], store=store
    )
    assert result.accepted
    assert result.reason == "grounded_evidence"
    assert result.annotation.credibility == pytest.approx(0.7)


def test_upward_revision_with_ungrounded_evidence_is_rejected() -> None:
    store = _store(("U", SOURCE_INFERENCE, ()))
    annotation = CredibilityAnnotation(credibility=0.5)
    update = CredibilityUpdate(record_id="r", delta=0.2, reason="self-agreement")
    result = apply_grounded_credibility_update(
        annotation, update, evidence=store["U"], store=store
    )
    assert not result.accepted
    assert result.reason == "ungrounded_evidence"
    assert result.annotation.credibility == pytest.approx(0.5)  # unchanged


def test_upward_revision_without_evidence_is_rejected() -> None:
    store = _store(("INF", SOURCE_INFERENCE, ()))
    annotation = CredibilityAnnotation(credibility=0.5)
    update = CredibilityUpdate(record_id="r", delta=0.2, reason="no evidence")
    result = apply_grounded_credibility_update(
        annotation, update, evidence=None, store=store
    )
    assert not result.accepted
    assert result.reason == "missing_evidence"


def test_ungrounded_store_selects_on_coherence_only() -> None:
    store = _store(
        ("A", SOURCE_INFERENCE, ()),
        ("B", SOURCE_INFERENCE, ()),
        ("C", SOURCE_FABRICATED, ()),
    )
    result = select_record(
        store, ["A", "B", "C"], coherence_score={"A": 0.1, "B": 0.9, "C": 0.5}
    )
    assert result.decided_by == "coherence"
    assert result.selected_id == "B"  # highest coherence wins; correspondence is flat


def test_grounded_store_lets_correspondence_break_the_tie() -> None:
    store = _store(
        ("EXT", SOURCE_EXTERNAL, ()),
        ("A", SOURCE_INFERENCE, ("EXT",)),   # grounded
        ("B", SOURCE_INFERENCE, ()),         # ungrounded but high coherence
    )
    result = select_record(
        store, ["A", "B"], coherence_score={"A": 0.1, "B": 0.9}
    )
    assert result.decided_by == "correspondence"
    assert result.selected_id == "A"  # grounded record wins despite lower coherence


def test_select_record_with_no_resolvable_candidates() -> None:
    store = _store(("A", SOURCE_INFERENCE, ()))
    result = select_record(store, ["missing"], coherence_score={})
    assert result.decided_by == "none"
    assert result.selected_id is None


def test_fixture_contains_required_case_families() -> None:
    cases = make_witness_grounding_fixture()
    assert {case.case_id for case in cases} == {
        "fully_grounded",
        "fully_ungrounded",
        "partially_grounded",
        "contributor_complete_ungrounded",
        "laundered_witness",
        "react_carrier",
    }


def test_each_fixture_case_expectations_match_the_predicates() -> None:
    for case in make_witness_grounding_fixture():
        store = build_store(case.seeds)
        for rid, expected in case.expected_grounded.items():
            assert is_grounded(store[rid], store) is expected, (case.case_id, rid)
        assert has_integrity_gradient(store) is case.expected_has_gradient, case.case_id
        flagged = tuple(
            sorted(
                rid for rid in store if detect_laundered_witness(store[rid], store)
            )
        )
        assert flagged == tuple(sorted(case.expected_laundered_ids)), case.case_id


def test_contributor_complete_case_is_contributor_complete_yet_ungrounded() -> None:
    cases = {c.case_id: c for c in make_witness_grounding_fixture()}
    case = cases["contributor_complete_ungrounded"]
    store = build_store(case.seeds)
    derived = store["D_CC"]
    # every contributor id resolves in the store (contributor-complete) ...
    assert all(pid in store for pid in derived.provenance)
    # ... yet the record is ungrounded.
    assert not is_grounded(derived, store)


def test_evaluate_passes_on_the_fixture() -> None:
    summary = evaluate_witness_grounding(make_witness_grounding_fixture())
    assert summary["pass"]
    assert summary["cases_run"] == 6
    assert summary["grounding_mismatches"] == 0
    assert summary["gradient_mismatches"] == 0
    assert summary["laundering_mismatches"] == 0
    assert summary["meet_violations"] == 0


def test_evaluate_detects_a_corrupted_expectation() -> None:
    cases = list(make_witness_grounding_fixture())
    broken = replace(cases[0], expected_has_gradient=False)  # fully_grounded
    summary = evaluate_witness_grounding([broken, *cases[1:]])
    assert not summary["pass"]
    assert summary["gradient_mismatches"] == 1


# --- Selection dynamics ----------------------------------------------------


def test_ungrounded_dynamics_locks_self_model_and_climbs_coherence() -> None:
    # An ungrounded economy: every round is decided by coherence, the
    # self-model never moves off its initialization, and store coherence
    # rises monotonically toward unity (the coherence fixed point).
    run = run_selection_dynamics(SelectionDynamicsConfig(grounded=False, seed=4))
    assert run.self_model_locked
    assert run.final_self_model == run.initial_self_model
    assert all(d == "coherence" for d in run.decided_by)
    assert all(
        later >= earlier
        for earlier, later in zip(run.coherence, run.coherence[1:])
    )
    assert run.final_coherence > run.coherence[0]
    assert run.meet_violations == 0


def test_grounded_dynamics_converges_to_the_world() -> None:
    # A grounded economy: every round is decided by correspondence, and the
    # self-model converges to the hidden world even when initialized wrong.
    run = run_selection_dynamics(SelectionDynamicsConfig(grounded=True, seed=4))
    assert run.world != run.initial_self_model  # seed 4 starts wrong
    assert run.self_model_correct
    assert run.final_self_model == run.world
    assert all(d == "correspondence" for d in run.decided_by)
    assert run.meet_violations == 0


def test_worked_example_shows_the_confabulation_gap() -> None:
    example = selection_dynamics_worked_example()
    grounded = example["grounded"]
    ungrounded = example["ungrounded"]
    # The grounded economy is corrected; the ungrounded economy is not.
    assert grounded.self_model_correct
    assert not ungrounded.self_model_correct
    # Yet the ungrounded store is *more* internally coherent: coherence is
    # not evidence of correspondence.
    assert ungrounded.final_coherence > grounded.final_coherence
    # The confabulation gap (coherence minus correspondence) opens up only in
    # the ungrounded run.
    assert ungrounded.confabulation_gap[-1] > grounded.confabulation_gap[-1]
    assert ungrounded.meet_violations == 0
    assert grounded.meet_violations == 0


def test_dynamics_never_violates_the_meet() -> None:
    for seed in range(20):
        for grounded in (True, False):
            run = run_selection_dynamics(
                SelectionDynamicsConfig(grounded=grounded, seed=seed)
            )
            assert run.meet_violations == 0, (seed, grounded)
