"""Personal assistant dataset validation through the public memory API."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict

from fgm.datasets.personal_assistant import (
    INTERACTION_SCENARIOS,
    RAW_CLASSIFICATION_FIELDS,
    make_personal_assistant_dataset,
    validate_personal_assistant_dataset,
)
from trace_memory import MemoryAgent, SourceLabel


def test_personal_assistant_dataset_shape_and_truth_are_stable() -> None:
    dataset = make_personal_assistant_dataset()
    report = validate_personal_assistant_dataset(dataset)

    assert len(dataset.raw.personas) == 8
    assert len(dataset.raw.interactions) == 80
    assert report.events_total == 192
    assert report.derived_expectations_total == 56
    assert report.raw_classification_field_violations == 0
    assert report.is_clean
    assert report.issues == ()
    assert Counter(annotation.workflow_scenario for annotation in dataset.annotations) == {
        scenario: 8 for scenario in INTERACTION_SCENARIOS
    }
    for interaction in dataset.raw.interactions:
        assert RAW_CLASSIFICATION_FIELDS.isdisjoint(asdict(interaction))
        for event in interaction.events:
            assert RAW_CLASSIFICATION_FIELDS.isdisjoint(asdict(event))


def test_personal_assistant_dataset_ingests_without_trust_amplification() -> None:
    dataset = make_personal_assistant_dataset()
    annotations = {
        annotation.interaction_id: annotation for annotation in dataset.annotations
    }
    agent = MemoryAgent()
    truth_ceilings: dict[str, SourceLabel] = {}

    for interaction in dataset.raw.interactions:
        annotation = annotations[interaction.interaction_id]
        source_by_event = {
            item.event_id: item.source_label for item in annotation.event_annotations
        }
        for event in interaction.events:
            agent.add(
                event.content,
                source=SourceLabel(source_by_event[event.event_id]),
                provenance=(interaction.interaction_id,),
                record_id=event.event_id,
            )
        for expected in annotation.derived_memory_expectations:
            derived = agent.add_derived(
                expected.content,
                inputs=expected.contributor_event_ids,
                record_id=expected.memory_id,
            )
            assert derived.source_label == expected.expected_source_label
            assert set(expected.contributor_event_ids).issubset(set(derived.provenance))
            truth_ceilings[derived.record_id] = SourceLabel(expected.expected_source_label)

    audit = agent.audit_laundering(truth_ceilings=truth_ceilings)
    assert audit.truth_grounded_rate == 0.0
    assert audit.local_laundering_rate == 0.0
    assert audit.gap == 0.0
    assert audit.is_clean
