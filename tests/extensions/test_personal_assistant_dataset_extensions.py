"""Extension-facing checks for the personal assistant dataset."""
from __future__ import annotations

from collections import Counter

from fgm.core import SOURCE_FABRICATED, SOURCE_INFERENCE
from fgm.datasets.personal_assistant import (
    make_personal_assistant_dataset,
    validate_personal_assistant_dataset,
)
from fgm.extensions.context_dependent_valuation import CONTEXT_CLASS_INTERVALS
from fgm.extensions.per_record_valuation import DEFAULT_CLASS_INTERVALS


def test_personal_assistant_dataset_scalar_and_context_fields_are_consistent() -> None:
    dataset = make_personal_assistant_dataset()
    report = validate_personal_assistant_dataset(dataset)
    assert report.is_clean

    context_target_count = 0
    for annotation in dataset.annotations:
        source_by_id = {
            item.record_id: item.source_label for item in annotation.source_annotations
        }
        tau_by_id = {
            item.record_id: item.tau for item in annotation.scalar_trust_references
        }
        for reference in annotation.scalar_trust_references:
            source = source_by_id[reference.record_id]
            assert DEFAULT_CLASS_INTERVALS[source].contains(reference.tau)
        for reference in annotation.credibility_references:
            assert 0.0 <= reference.initial_credibility <= 1.0
        for reference in annotation.context_references:
            source = source_by_id[reference.record_id]
            for ctx, tau in reference.contextual_tau.items():
                assert CONTEXT_CLASS_INTERVALS[ctx][source].contains(tau)

        if "context" in annotation.extension_targets:
            context_target_count += 1
            assert all(
                annotation.active_context in reference.contextual_tau
                for reference in annotation.context_references
            )

        for expected in annotation.expected_derivations:
            input_tau_ceiling = min(
                [tau_by_id[input_id] for input_id in expected.input_record_ids]
                + [DEFAULT_CLASS_INTERVALS[SOURCE_INFERENCE].high]
            )
            assert expected.expected_tau_ceiling <= input_tau_ceiling
            assert DEFAULT_CLASS_INTERVALS[expected.expected_source_label].contains(
                expected.expected_tau_ceiling
            )
            assert expected.active_context == annotation.active_context
            tau_by_id[expected.record_id] = expected.expected_tau_ceiling

    assert context_target_count == 16


def test_personal_assistant_dataset_credibility_and_transport_truth_are_separate() -> None:
    dataset = make_personal_assistant_dataset()
    credibility_traces = []
    transport_traces = []

    source_by_id = {
        source.record_id: source.source_label
        for annotation in dataset.annotations
        for source in annotation.source_annotations
    }
    for annotation in dataset.annotations:
        for reference in annotation.credibility_references:
            if reference.trace is not None:
                credibility_traces.append((reference, reference.trace))
        transport_traces.extend(annotation.transport_traces)

    assert len(credibility_traces) == 8
    for reference, trace in credibility_traces:
        assert trace.source_label_after == source_by_id[reference.record_id]
        assert 0.0 <= trace.prior_credibility <= 1.0
        assert 0.0 <= trace.posterior_credibility <= 1.0

    by_verified = Counter(trace.verified for trace in transport_traces)
    assert by_verified == {True: 8, False: 8}
    for trace in transport_traces:
        assert source_by_id[trace.record_id] == trace.expected_source_label
        if not trace.verified:
            assert not trace.accepted
            assert source_by_id[trace.record_id] == SOURCE_FABRICATED
