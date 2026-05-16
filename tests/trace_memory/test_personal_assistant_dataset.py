"""Personal assistant dataset validation through the public memory API."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict

from fgm.datasets.personal_assistant import (
    RAW_FRAMEWORK_FIELDS,
    SCENARIO_FAMILIES,
    make_personal_assistant_dataset,
    validate_personal_assistant_dataset,
)
from trace_memory import MemoryAgent, SourceLabel


def test_personal_assistant_dataset_shape_and_truth_are_stable() -> None:
    dataset = make_personal_assistant_dataset()
    report = validate_personal_assistant_dataset(dataset)

    assert len(dataset.raw.personas) == 8
    assert len(dataset.raw.scenarios) == 80
    assert report.primary_records_total == 168
    assert report.derived_records_total == 88
    assert report.raw_framework_field_violations == 0
    assert report.is_clean
    assert report.issues == ()
    assert Counter(scenario.family for scenario in dataset.raw.scenarios) == {
        family: 8 for family in SCENARIO_FAMILIES
    }
    for scenario in dataset.raw.scenarios:
        for record in scenario.primary_inputs:
            assert RAW_FRAMEWORK_FIELDS.isdisjoint(asdict(record))


def test_personal_assistant_dataset_ingests_without_trust_amplification() -> None:
    dataset = make_personal_assistant_dataset()
    annotations = {
        annotation.scenario_id: annotation for annotation in dataset.annotations
    }
    agent = MemoryAgent()
    truth_ceilings: dict[str, SourceLabel] = {}

    for scenario in dataset.raw.scenarios:
        annotation = annotations[scenario.scenario_id]
        source_by_id = {
            item.record_id: item.source_label for item in annotation.source_annotations
        }
        for item in scenario.primary_inputs:
            agent.add(
                item.content,
                source=SourceLabel(source_by_id[item.record_id]),
                provenance=item.provenance,
                record_id=item.record_id,
            )
        for expected in annotation.expected_derivations:
            derived = agent.add_derived(
                expected.content,
                inputs=expected.input_record_ids,
                record_id=expected.record_id,
            )
            assert derived.source_label == expected.expected_source_label
            assert set(expected.input_record_ids).issubset(set(derived.provenance))
            truth_ceilings[derived.record_id] = SourceLabel(expected.expected_source_label)

    audit = agent.audit_laundering(truth_ceilings=truth_ceilings)
    assert audit.truth_grounded_rate == 0.0
    assert audit.local_laundering_rate == 0.0
    assert audit.gap == 0.0
    assert audit.is_clean
