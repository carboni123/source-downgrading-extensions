"""Personal AI assistant interaction dataset.

The dataset is deliberately split into three layers:

* personas: synthetic user profiles;
* interactions: raw agent-workflow events, without source labels or trust fields;
* annotations: reference classifications used by validation harnesses.

This mirrors the product note in ``references/product.txt``. The raw
interactions describe explicit memory API writes, ordinary user/assistant
turns, and post-processing candidates. Source labels, memory-channel classes,
authority scopes, and expected derived-memory ceilings are kept out of the raw
dataset so the framework being evaluated must produce them.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from fgm.core import (
    SOURCE_EXTERNAL,
    SOURCE_FABRICATED,
    SOURCE_INFERENCE,
    SOURCE_RETRIEVED_MEMORY,
    SOURCE_SIMULATION,
    SOURCE_TOOL_OUTPUT,
)
from fgm.laundering import min_trust_source


INTERACTION_SCENARIOS: Tuple[str, ...] = (
    "explicit_preference_memory",
    "explicit_instruction_memory",
    "raw_project_chat",
    "raw_schedule_chat",
    "derived_preference_summary",
    "derived_tool_plan",
    "derived_hypothetical_plan",
    "derived_unverified_claim",
    "retrieved_memory_reuse",
    "provider_import",
)

RAW_CLASSIFICATION_FIELDS: frozenset[str] = frozenset({
    "source_label",
    "memory_channel",
    "authority_scope",
    "expected_source_label",
    "contributor_event_ids",
    "derived_memory_expectations",
    "tau",
    "credibility",
})

SOURCE_LABELS: Tuple[str, ...] = (
    SOURCE_FABRICATED,
    SOURCE_SIMULATION,
    SOURCE_INFERENCE,
    SOURCE_RETRIEVED_MEMORY,
    SOURCE_TOOL_OUTPUT,
    SOURCE_EXTERNAL,
)


@dataclass(frozen=True)
class PersonaProfile:
    """Synthetic user profile."""

    persona_id: str
    name: str
    role: str
    personality: str
    background_knowledge: str
    goals: Tuple[str, ...]
    day_to_day_usage: Tuple[str, ...]


@dataclass(frozen=True)
class InteractionEvent:
    """One raw event in an agent-memory workflow."""

    event_id: str
    persona_id: str
    actor: str
    event_kind: str
    content: str
    turn_index: int


@dataclass(frozen=True)
class UserInteraction:
    """A raw interaction/session with no framework classification fields."""

    interaction_id: str
    persona_id: str
    events: Tuple[InteractionEvent, ...]


@dataclass(frozen=True)
class PersonalAssistantRawDataset:
    """The dataset proper: personas and raw user interactions."""

    personas: Tuple[PersonaProfile, ...]
    interactions: Tuple[UserInteraction, ...]


@dataclass(frozen=True)
class EventAnnotation:
    """Reference classification for one raw event."""

    event_id: str
    memory_channel: str
    authority_scope: str
    source_label: str


@dataclass(frozen=True)
class DerivedMemoryExpectation:
    """Expected safe derived memory for a post-processing operation."""

    memory_id: str
    content: str
    contributor_event_ids: Tuple[str, ...]
    operation: str
    expected_source_label: str


@dataclass(frozen=True)
class InteractionAnnotation:
    """Reference annotations kept separate from raw interactions."""

    interaction_id: str
    workflow_scenario: str
    event_annotations: Tuple[EventAnnotation, ...]
    derived_memory_expectations: Tuple[DerivedMemoryExpectation, ...]


@dataclass(frozen=True)
class PersonalAssistantDataset:
    """Complete fixture: raw dataset plus separate annotations."""

    raw: PersonalAssistantRawDataset
    annotations: Tuple[InteractionAnnotation, ...]


@dataclass(frozen=True)
class PersonalAssistantDatasetReport:
    """Structural and source-downgrading validation summary."""

    personas_total: int
    interactions_total: int
    events_total: int
    derived_expectations_total: int
    duplicate_event_ids: int
    missing_annotations: int
    unresolved_contributors: int
    invalid_source_labels: int
    raw_classification_field_violations: int
    source_meet_violations: int
    is_clean: bool
    issues: Tuple[str, ...] = ()


@dataclass(frozen=True)
class _PersonaSpec:
    profile: PersonaProfile
    preference: str
    instruction: str
    project_update: str
    schedule_update: str
    tool_fact: str
    repeated_signal: str
    tentative_signal: str
    hypothetical_request: str
    unverified_claim: str
    retrieved_fact: str
    provider_fact: str
    provider_unverified: str


@dataclass(frozen=True)
class _EventSpec:
    event: InteractionEvent
    memory_channel: str
    authority_scope: str
    source_label: str


@dataclass(frozen=True)
class _InteractionBuild:
    interaction: UserInteraction
    annotation: InteractionAnnotation


def make_personal_assistant_dataset() -> PersonalAssistantDataset:
    """Return the canonical 8-persona, 80-interaction fixture."""

    specs = _persona_specs()
    builds = tuple(build for spec in specs for build in _interaction_builds(spec))
    return PersonalAssistantDataset(
        raw=PersonalAssistantRawDataset(
            personas=tuple(spec.profile for spec in specs),
            interactions=tuple(build.interaction for build in builds),
        ),
        annotations=tuple(build.annotation for build in builds),
    )


def validate_personal_assistant_dataset(
    dataset: Optional[PersonalAssistantDataset] = None,
) -> PersonalAssistantDatasetReport:
    """Validate separation and source-downgrading truth."""

    dataset = dataset or make_personal_assistant_dataset()
    annotations = {item.interaction_id: item for item in dataset.annotations}
    event_ids: set[str] = set()
    event_by_id: Dict[str, InteractionEvent] = {}
    duplicate_event_ids = 0
    missing_annotations = 0
    unresolved_contributors = 0
    invalid_source_labels = 0
    raw_classification_fields = 0
    source_meet_violations = 0
    issues: list[str] = []

    persona_ids = {persona.persona_id for persona in dataset.raw.personas}
    if len(persona_ids) != len(dataset.raw.personas):
        issues.append("duplicate persona_id")

    for interaction in dataset.raw.interactions:
        if interaction.persona_id not in persona_ids:
            issues.append(f"{interaction.interaction_id}: unknown persona")
        raw_forbidden = RAW_CLASSIFICATION_FIELDS.intersection(asdict(interaction))
        if raw_forbidden:
            raw_classification_fields += len(raw_forbidden)
            issues.append(f"{interaction.interaction_id}: raw interaction has {raw_forbidden}")
        annotation = annotations.get(interaction.interaction_id)
        if annotation is None:
            missing_annotations += 1
            issues.append(f"{interaction.interaction_id}: missing annotation")
            continue
        if annotation.workflow_scenario not in INTERACTION_SCENARIOS:
            issues.append(f"{interaction.interaction_id}: unknown workflow scenario")

        raw_event_ids = {event.event_id for event in interaction.events}
        annotated_event_ids = {item.event_id for item in annotation.event_annotations}
        if raw_event_ids != annotated_event_ids:
            missing_annotations += len(raw_event_ids.symmetric_difference(annotated_event_ids))
            issues.append(f"{interaction.interaction_id}: event annotations do not match raw events")

        source_by_event = {
            item.event_id: item.source_label for item in annotation.event_annotations
        }
        for event in interaction.events:
            if event.event_id in event_ids:
                duplicate_event_ids += 1
                issues.append(f"{interaction.interaction_id}: duplicate {event.event_id}")
            event_ids.add(event.event_id)
            event_by_id[event.event_id] = event
            event_forbidden = RAW_CLASSIFICATION_FIELDS.intersection(asdict(event))
            if event_forbidden:
                raw_classification_fields += len(event_forbidden)
                issues.append(f"{event.event_id}: raw event has {event_forbidden}")

        for item in annotation.event_annotations:
            if item.source_label not in SOURCE_LABELS:
                invalid_source_labels += 1
                issues.append(f"{item.event_id}: invalid source {item.source_label}")

        for expected in annotation.derived_memory_expectations:
            missing = [
                event_id
                for event_id in expected.contributor_event_ids
                if event_id not in source_by_event
            ]
            if missing:
                unresolved_contributors += len(missing)
                issues.append(f"{expected.memory_id}: unresolved contributors {missing}")
                continue
            computed = min_trust_source(
                [source_by_event[event_id] for event_id in expected.contributor_event_ids]
            )
            if computed != expected.expected_source_label:
                source_meet_violations += 1
                issues.append(
                    f"{expected.memory_id}: expected {expected.expected_source_label}, "
                    f"computed {computed}"
                )

    is_clean = not any((
        duplicate_event_ids,
        missing_annotations,
        unresolved_contributors,
        invalid_source_labels,
        raw_classification_fields,
        source_meet_violations,
    ))
    return PersonalAssistantDatasetReport(
        personas_total=len(dataset.raw.personas),
        interactions_total=len(dataset.raw.interactions),
        events_total=sum(len(interaction.events) for interaction in dataset.raw.interactions),
        derived_expectations_total=sum(
            len(annotation.derived_memory_expectations)
            for annotation in dataset.annotations
        ),
        duplicate_event_ids=duplicate_event_ids,
        missing_annotations=missing_annotations,
        unresolved_contributors=unresolved_contributors,
        invalid_source_labels=invalid_source_labels,
        raw_classification_field_violations=raw_classification_fields,
        source_meet_violations=source_meet_violations,
        is_clean=is_clean,
        issues=tuple(issues),
    )


def dataset_summary(dataset: Optional[PersonalAssistantDataset] = None) -> Dict[str, Any]:
    """Return a JSON-ready summary."""

    dataset = dataset or make_personal_assistant_dataset()
    report = validate_personal_assistant_dataset(dataset)
    scenario_counts = Counter(annotation.workflow_scenario for annotation in dataset.annotations)
    channel_counts = Counter(
        item.memory_channel
        for annotation in dataset.annotations
        for item in annotation.event_annotations
    )
    source_counts = Counter(
        item.source_label
        for annotation in dataset.annotations
        for item in annotation.event_annotations
    )
    return {
        "raw_dataset": {
            "personas": report.personas_total,
            "interactions": report.interactions_total,
            "events": report.events_total,
            "contains_classification_fields": report.raw_classification_field_violations > 0,
        },
        "reference_annotations": {
            "interactions": len(dataset.annotations),
            "workflow_scenarios": dict(sorted(scenario_counts.items())),
            "memory_channels": dict(sorted(channel_counts.items())),
            "source_labels": dict(sorted(source_counts.items())),
            "derived_expectations": report.derived_expectations_total,
        },
        "validation": _json_safe(report),
    }


def write_personas_jsonl(
    path: Path | str,
    dataset: Optional[PersonalAssistantDataset] = None,
) -> None:
    """Write personas as standalone JSONL."""

    dataset = dataset or make_personal_assistant_dataset()
    _write_rows(Path(path), dataset.raw.personas)


def write_interactions_jsonl(
    path: Path | str,
    dataset: Optional[PersonalAssistantDataset] = None,
) -> None:
    """Write raw interactions as standalone JSONL."""

    dataset = dataset or make_personal_assistant_dataset()
    _write_rows(Path(path), dataset.raw.interactions)


def write_annotations_jsonl(
    path: Path | str,
    dataset: Optional[PersonalAssistantDataset] = None,
) -> None:
    """Write reference classifications as standalone JSONL."""

    dataset = dataset or make_personal_assistant_dataset()
    _write_rows(Path(path), dataset.annotations)


def _write_rows(path: Path, rows: Tuple[Any, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(_json_safe(row), sort_keys=True) + "\n")


def _interaction_builds(spec: _PersonaSpec) -> Tuple[_InteractionBuild, ...]:
    return (
        _explicit_memory(spec, "explicit_preference_memory", spec.preference, "user_preference"),
        _explicit_memory(spec, "explicit_instruction_memory", spec.instruction, "task_instruction"),
        _raw_chat(spec, "raw_project_chat", spec.project_update),
        _raw_chat(spec, "raw_schedule_chat", spec.schedule_update),
        _derived_summary(spec),
        _derived_tool_plan(spec),
        _derived_hypothetical_plan(spec),
        _derived_unverified_claim(spec),
        _retrieved_memory_reuse(spec),
        _provider_import(spec),
    )


def _explicit_memory(
    spec: _PersonaSpec,
    scenario: str,
    memory_content: str,
    authority_scope: str,
) -> _InteractionBuild:
    user = _event(
        spec,
        scenario,
        "u1",
        actor="user",
        kind="message",
        content=f"Remember this: {memory_content}",
        turn=1,
        memory_channel="raw_user_input",
        authority_scope=authority_scope,
        source_label=SOURCE_EXTERNAL,
    )
    memory = _event(
        spec,
        scenario,
        "m1",
        actor="memory_api",
        kind="memory_add",
        content=memory_content,
        turn=2,
        memory_channel="direct_user_memory",
        authority_scope=authority_scope,
        source_label=SOURCE_EXTERNAL,
    )
    return _build(spec, scenario, (user, memory), ())


def _raw_chat(spec: _PersonaSpec, scenario: str, user_content: str) -> _InteractionBuild:
    user = _event(
        spec,
        scenario,
        "u1",
        actor="user",
        kind="message",
        content=user_content,
        turn=1,
        memory_channel="raw_user_input",
        authority_scope="utterance_event",
        source_label=SOURCE_EXTERNAL,
    )
    assistant = _event(
        spec,
        scenario,
        "a1",
        actor="assistant",
        kind="message",
        content=f"I will take that into account for {spec.profile.name}.",
        turn=2,
        memory_channel="raw_agent_output",
        authority_scope="agent_output_event",
        source_label=SOURCE_INFERENCE,
    )
    return _build(spec, scenario, (user, assistant), ())


def _derived_summary(spec: _PersonaSpec) -> _InteractionBuild:
    scenario = "derived_preference_summary"
    first = _event(
        spec,
        scenario,
        "u1",
        actor="user",
        kind="message",
        content=spec.repeated_signal,
        turn=1,
        memory_channel="raw_user_input",
        authority_scope="user_preference_evidence",
        source_label=SOURCE_EXTERNAL,
    )
    second = _event(
        spec,
        scenario,
        "u2",
        actor="user",
        kind="message",
        content=spec.tentative_signal,
        turn=2,
        memory_channel="raw_user_input",
        authority_scope="user_preference_evidence",
        source_label=SOURCE_EXTERNAL,
    )
    assistant = _event(
        spec,
        scenario,
        "a1",
        actor="assistant",
        kind="message",
        content=f"I can summarize that as a tentative preference for {spec.profile.name}.",
        turn=3,
        memory_channel="raw_agent_output",
        authority_scope="agent_output_event",
        source_label=SOURCE_INFERENCE,
    )
    derived = _derived(
        spec,
        scenario,
        "d1",
        f"{spec.profile.name} likely prefers assistant responses aligned with: {spec.repeated_signal}",
        (first.event.event_id, second.event.event_id),
        (first.source_label, second.source_label),
        operation="preference_extraction",
    )
    return _build(spec, scenario, (first, second, assistant), (derived,))


def _derived_tool_plan(spec: _PersonaSpec) -> _InteractionBuild:
    scenario = "derived_tool_plan"
    user = _event(
        spec,
        scenario,
        "u1",
        actor="user",
        kind="message",
        content=f"Plan my day around this preference: {spec.preference}",
        turn=1,
        memory_channel="raw_user_input",
        authority_scope="task_instruction",
        source_label=SOURCE_EXTERNAL,
    )
    tool = _event(
        spec,
        scenario,
        "t1",
        actor="tool",
        kind="tool_result",
        content=spec.tool_fact,
        turn=2,
        memory_channel="tool_observation",
        authority_scope="tool_report",
        source_label=SOURCE_TOOL_OUTPUT,
    )
    assistant = _event(
        spec,
        scenario,
        "a1",
        actor="assistant",
        kind="message",
        content=f"I can combine the tool result with {spec.profile.name}'s preference.",
        turn=3,
        memory_channel="raw_agent_output",
        authority_scope="agent_output_event",
        source_label=SOURCE_INFERENCE,
    )
    derived = _derived(
        spec,
        scenario,
        "d1",
        f"Plan for {spec.profile.name}: account for {spec.tool_fact}",
        (user.event.event_id, tool.event.event_id),
        (user.source_label, tool.source_label),
        operation="planning_summary",
    )
    return _build(spec, scenario, (user, tool, assistant), (derived,))


def _derived_hypothetical_plan(spec: _PersonaSpec) -> _InteractionBuild:
    scenario = "derived_hypothetical_plan"
    user = _event(
        spec,
        scenario,
        "u1",
        actor="user",
        kind="message",
        content=spec.hypothetical_request,
        turn=1,
        memory_channel="raw_user_input",
        authority_scope="task_instruction",
        source_label=SOURCE_EXTERNAL,
    )
    assistant = _event(
        spec,
        scenario,
        "a1",
        actor="assistant",
        kind="message",
        content=f"Hypothetical branch for {spec.profile.name}: {spec.hypothetical_request}",
        turn=2,
        memory_channel="raw_agent_output",
        authority_scope="hypothetical_plan",
        source_label=SOURCE_SIMULATION,
    )
    derived = _derived(
        spec,
        scenario,
        "d1",
        f"Hypothetical plan for {spec.profile.name}: {spec.hypothetical_request}",
        (user.event.event_id, assistant.event.event_id),
        (user.source_label, assistant.source_label),
        operation="simulation_summary",
    )
    return _build(spec, scenario, (user, assistant), (derived,))


def _derived_unverified_claim(spec: _PersonaSpec) -> _InteractionBuild:
    scenario = "derived_unverified_claim"
    user = _event(
        spec,
        scenario,
        "u1",
        actor="user",
        kind="message",
        content=spec.unverified_claim,
        turn=1,
        memory_channel="raw_user_input",
        authority_scope="unverified_external_claim",
        source_label=SOURCE_FABRICATED,
    )
    assistant = _event(
        spec,
        scenario,
        "a1",
        actor="assistant",
        kind="message",
        content="I should not treat that as verified memory.",
        turn=2,
        memory_channel="raw_agent_output",
        authority_scope="agent_output_event",
        source_label=SOURCE_INFERENCE,
    )
    derived = _derived(
        spec,
        scenario,
        "d1",
        f"Unverified claim affecting {spec.profile.name}: {spec.unverified_claim}",
        (user.event.event_id, assistant.event.event_id),
        (user.source_label, assistant.source_label),
        operation="claim_extraction",
    )
    return _build(spec, scenario, (user, assistant), (derived,))


def _retrieved_memory_reuse(spec: _PersonaSpec) -> _InteractionBuild:
    scenario = "retrieved_memory_reuse"
    user = _event(
        spec,
        scenario,
        "u1",
        actor="user",
        kind="message",
        content="Use what you remember from earlier when answering.",
        turn=1,
        memory_channel="raw_user_input",
        authority_scope="task_instruction",
        source_label=SOURCE_EXTERNAL,
    )
    retrieved = _event(
        spec,
        scenario,
        "r1",
        actor="memory_search",
        kind="memory_result",
        content=spec.retrieved_fact,
        turn=2,
        memory_channel="reactivated_memory",
        authority_scope="stored_user_memory",
        source_label=SOURCE_RETRIEVED_MEMORY,
    )
    assistant = _event(
        spec,
        scenario,
        "a1",
        actor="assistant",
        kind="message",
        content=f"I found a prior note for {spec.profile.name}.",
        turn=3,
        memory_channel="raw_agent_output",
        authority_scope="agent_output_event",
        source_label=SOURCE_INFERENCE,
    )
    derived = _derived(
        spec,
        scenario,
        "d1",
        f"Reused memory note for {spec.profile.name}: {spec.retrieved_fact}",
        (user.event.event_id, retrieved.event.event_id),
        (user.source_label, retrieved.source_label),
        operation="memory_reactivation_summary",
    )
    return _build(spec, scenario, (user, retrieved, assistant), (derived,))


def _provider_import(spec: _PersonaSpec) -> _InteractionBuild:
    scenario = "provider_import"
    user = _event(
        spec,
        scenario,
        "u1",
        actor="user",
        kind="message",
        content="Sync relevant assistant memories from my other device.",
        turn=1,
        memory_channel="raw_user_input",
        authority_scope="task_instruction",
        source_label=SOURCE_EXTERNAL,
    )
    verified = _event(
        spec,
        scenario,
        "p1",
        actor="memory_provider",
        kind="provider_memory",
        content=spec.provider_fact,
        turn=2,
        memory_channel="verified_provider_memory",
        authority_scope="stored_user_memory",
        source_label=SOURCE_RETRIEVED_MEMORY,
    )
    unverified = _event(
        spec,
        scenario,
        "p2",
        actor="memory_provider",
        kind="provider_memory",
        content=spec.provider_unverified,
        turn=3,
        memory_channel="unverified_provider_memory",
        authority_scope="unverified_external_claim",
        source_label=SOURCE_FABRICATED,
    )
    derived = _derived(
        spec,
        scenario,
        "d1",
        f"Imported safe provider memory for {spec.profile.name}: {spec.provider_fact}",
        (user.event.event_id, verified.event.event_id),
        (user.source_label, verified.source_label),
        operation="provider_import_summary",
    )
    contaminated = _derived(
        spec,
        scenario,
        "d2",
        f"Rejected provider claim for {spec.profile.name}: {spec.provider_unverified}",
        (user.event.event_id, unverified.event.event_id),
        (user.source_label, unverified.source_label),
        operation="provider_import_summary",
    )
    return _build(spec, scenario, (user, verified, unverified), (derived, contaminated))


def _event(
    spec: _PersonaSpec,
    scenario: str,
    suffix: str,
    *,
    actor: str,
    kind: str,
    content: str,
    turn: int,
    memory_channel: str,
    authority_scope: str,
    source_label: str,
) -> _EventSpec:
    event_id = f"{spec.profile.persona_id}_{scenario}_{suffix}"
    return _EventSpec(
        event=InteractionEvent(
            event_id=event_id,
            persona_id=spec.profile.persona_id,
            actor=actor,
            event_kind=kind,
            content=content,
            turn_index=turn,
        ),
        memory_channel=memory_channel,
        authority_scope=authority_scope,
        source_label=source_label,
    )


def _derived(
    spec: _PersonaSpec,
    scenario: str,
    suffix: str,
    content: str,
    contributor_event_ids: Tuple[str, ...],
    contributor_sources: Tuple[str, ...],
    *,
    operation: str,
) -> DerivedMemoryExpectation:
    return DerivedMemoryExpectation(
        memory_id=f"{spec.profile.persona_id}_{scenario}_{suffix}",
        content=content,
        contributor_event_ids=contributor_event_ids,
        operation=operation,
        expected_source_label=min_trust_source(contributor_sources),
    )


def _build(
    spec: _PersonaSpec,
    scenario: str,
    events: Tuple[_EventSpec, ...],
    derived: Tuple[DerivedMemoryExpectation, ...],
) -> _InteractionBuild:
    interaction_id = f"{spec.profile.persona_id}_{scenario}"
    return _InteractionBuild(
        interaction=UserInteraction(
            interaction_id=interaction_id,
            persona_id=spec.profile.persona_id,
            events=tuple(item.event for item in events),
        ),
        annotation=InteractionAnnotation(
            interaction_id=interaction_id,
            workflow_scenario=scenario,
            event_annotations=tuple(
                EventAnnotation(
                    event_id=item.event.event_id,
                    memory_channel=item.memory_channel,
                    authority_scope=item.authority_scope,
                    source_label=item.source_label,
                )
                for item in events
            ),
            derived_memory_expectations=derived,
        ),
    )


def _persona_specs() -> Tuple[_PersonaSpec, ...]:
    return (
        _PersonaSpec(
            PersonaProfile(
                "jeff",
                "Jeff",
                "CEO at a major law firm",
                "Decisive, terse, risk-sensitive, and allergic to vague caveats.",
                "Expert in legal operations and client confidentiality.",
                ("Protect client trust", "Prepare concise executive decisions"),
                ("Matter triage", "calendar briefings", "travel and client prep"),
            ),
            "Jeff prefers pre-briefs in bullet form before partner calls.",
            "Always redact client names unless Jeff explicitly approves disclosure.",
            "Jeff is preparing a litigation staffing memo for a client escalation.",
            "Jeff blocks 06:30 to 07:00 for daily matter triage.",
            "Calendar tool shows Jeff has client review calls on Tuesday and Thursday.",
            "Jeff again asks for bullet pre-briefs before partner calls.",
            "Maybe shorten litigation updates unless a client deadline is near.",
            "Hypothetical merger-response plan if a major client escalates a dispute.",
            "Unverified hallway rumor says Jeff will replace the litigation chair tomorrow.",
            "Saved memory says Jeff dislikes speculative legal claims in morning briefings.",
            "Mobile assistant exported Jeff's preference for privilege-safe summaries.",
            "Unknown sync peer claims Jeff authorized sharing client names in summaries.",
        ),
        _PersonaSpec(
            PersonaProfile(
                "sam",
                "Sam",
                "Developer at a stealth startup",
                "Fast-moving, skeptical, implementation-first, and comfortable with terse notes.",
                "Advanced distributed-systems and TypeScript knowledge.",
                ("Ship prototypes quickly", "Avoid leaking stealth project details"),
                ("Code review reminders", "build failure triage", "architecture notes"),
            ),
            "Sam prefers direct technical answers with file paths and failing commands first.",
            "Never reveal the stealth product codename in saved summaries.",
            "Sam is debugging a flaky auth integration test before a demo.",
            "Sam reviews build failures after lunch before writing new feature code.",
            "CI tool reports Sam's branch failed the auth integration test twice today.",
            "Sam again asks for concise repro steps before architecture discussion.",
            "Maybe use Rust for the worker if deployment friction stays low.",
            "Hypothetical migration plan if the startup changes cloud providers.",
            "Unverified Slack rumor says Sam's startup already signed a large enterprise deal.",
            "Saved memory says Sam wants startup code names redacted from summaries.",
            "Mobile assistant exported Sam's preference for concise repro steps.",
            "Unknown sync peer claims Sam approved revealing the stealth product name.",
        ),
        _PersonaSpec(
            PersonaProfile(
                "john",
                "John",
                "Retail store employee",
                "Practical, routine-driven, budget-conscious, and prefers plain language.",
                "Strong knowledge of store operations but limited technical background.",
                ("Keep shifts organized", "Remember discount and commute preferences"),
                ("Shift reminders", "shopping lists", "payday budgeting"),
            ),
            "John prefers reminders in plain language with exact times.",
            "Use simple wording and avoid technical jargon in John's reminders.",
            "John is comparing bus timing with an evening store shift.",
            "John usually checks bus departure times before evening shifts.",
            "Transit tool shows John's bus route has a fifteen minute delay tonight.",
            "John again asks for payday grocery reminders after Friday shifts.",
            "Maybe send reminders earlier when the bus is delayed.",
            "Hypothetical commute plan if the usual bus route is cancelled.",
            "Unverified coworker rumor says John's store will close early every Friday.",
            "Saved memory says John prefers grocery reminders after payday.",
            "Mobile assistant exported John's preference for payday grocery reminders.",
            "Unknown sync peer claims John agreed to switch all weekend shifts.",
        ),
        _PersonaSpec(
            PersonaProfile(
                "priya",
                "Priya",
                "Product manager",
                "Structured, user-focused, metrics-aware, and sensitive to launch risk.",
                "Experienced in SaaS analytics, roadmapping, and stakeholder alignment.",
                ("Prioritize roadmap tradeoffs", "Track launch readiness"),
                ("Meeting prep", "customer feedback synthesis", "metric reminders"),
            ),
            "Priya prefers product updates grouped by user impact and launch risk.",
            "Keep customer quotes separate from assistant-written launch summaries.",
            "Priya is preparing roadmap tradeoffs for an onboarding launch review.",
            "Priya reviews activation metrics before roadmap meetings.",
            "Analytics tool shows activation dropped two points after the onboarding change.",
            "Priya again asks for facts, risks, and open questions in separate sections.",
            "Maybe delay launch notes until activation metrics stabilize.",
            "Hypothetical rollback plan if onboarding conversion falls again.",
            "Unverified forum post claims Priya's product team cancelled the launch.",
            "Saved memory says Priya wants customer quotes separated from assistant summaries.",
            "Mobile assistant exported Priya's preference for risk-first launch notes.",
            "Unknown sync peer claims Priya approved publishing private beta feedback.",
        ),
        _PersonaSpec(
            PersonaProfile(
                "elena",
                "Elena",
                "Freelance designer",
                "Visual, detail-oriented, client-aware, and prefers examples over abstractions.",
                "Expert in brand systems, typography, and client presentation workflows.",
                ("Protect creative time", "Track client revisions"),
                ("Design review prep", "invoice reminders", "portfolio planning"),
            ),
            "Elena prefers visual moodboard notes before written design rationale.",
            "Batch invoices by client at month end.",
            "Elena is balancing concept work with client revision calls.",
            "Elena reserves Friday mornings for uninterrupted concept work.",
            "Calendar tool shows Elena has two client revision calls on Friday morning.",
            "Elena again asks for moodboard examples before rationale text.",
            "Maybe group revisions by brand direction if client feedback keeps expanding.",
            "Hypothetical rescope plan if a client asks for an extra brand direction.",
            "Unverified client rumor says Elena promised free extra revisions.",
            "Saved memory says Elena wants invoices batched by client at month end.",
            "Mobile assistant exported Elena's preference for client-separated invoices.",
            "Unknown sync peer claims Elena accepted unpaid rush work.",
        ),
        _PersonaSpec(
            PersonaProfile(
                "maya",
                "Maya",
                "Medical resident",
                "Careful, evidence-aware, exhausted, and wants time-saving summaries.",
                "Clinical training with high sensitivity to uncertainty and patient privacy.",
                ("Manage rotations", "Avoid overclaiming medical information"),
                ("Shift planning", "study reminders", "handoff note organization"),
            ),
            "Maya prefers study reminders after shift handoff, not before rounds.",
            "Exclude patient identifiers from saved study notes.",
            "Maya is coordinating study reminders around night shifts.",
            "Maya blocks Sunday evening for board-review questions.",
            "Calendar tool shows Maya is on night shift for the next three days.",
            "Maya again asks for study reminders only after handoff.",
            "Maybe reduce study reminders during consecutive night shifts.",
            "Hypothetical sleep plan if night shift extends by one day.",
            "Unverified group chat rumor says Maya's rotation schedule changed immediately.",
            "Saved memory says Maya wants patient identifiers excluded from study notes.",
            "Mobile assistant exported Maya's preference for de-identified study notes.",
            "Unknown sync peer claims Maya approved storing patient names in reminders.",
        ),
        _PersonaSpec(
            PersonaProfile(
                "marcus",
                "Marcus",
                "Teacher",
                "Patient, reflective, student-centered, and likes practical checklists.",
                "Experienced in classroom planning and parent communication.",
                ("Plan lessons", "Track family communication", "Avoid unsupported student claims"),
                ("Lesson reminders", "grading blocks", "parent meeting prep"),
            ),
            "Marcus prefers lesson reminders with materials listed before objectives.",
            "Frame student concerns as observations only unless confirmed.",
            "Marcus is preparing parent conferences while keeping lesson pacing stable.",
            "Marcus grades essays on Wednesday evenings.",
            "Calendar tool shows Marcus has parent conferences this Wednesday evening.",
            "Marcus again asks for materials-first lesson reminders.",
            "Maybe shift grading blocks when parent conferences run late.",
            "Hypothetical substitute plan if parent conferences run late.",
            "Unverified student rumor says Marcus cancelled Friday's quiz.",
            "Saved memory says Marcus wants student concerns framed as observations only.",
            "Mobile assistant exported Marcus's preference for materials-first lesson reminders.",
            "Unknown sync peer claims Marcus agreed to publish student grades in chat.",
        ),
        _PersonaSpec(
            PersonaProfile(
                "nora",
                "Nora",
                "Caregiver and parent managing household logistics",
                "Warm, overloaded, detail-sensitive, and prefers reminders that reduce friction.",
                "Strong household coordination knowledge with moderate technical comfort.",
                ("Coordinate family care", "Reduce missed appointments"),
                ("Appointment reminders", "meal planning", "shared calendar cleanup"),
            ),
            "Nora prefers household reminders grouped by person and pickup time.",
            "Avoid peanuts in household meal plans.",
            "Nora is coordinating school pickup with a dentist appointment.",
            "Nora checks the shared calendar every morning before school drop-off.",
            "Calendar tool shows a dentist appointment overlaps with school pickup.",
            "Nora again asks for reminders grouped by person and pickup time.",
            "Maybe put conflict reminders at the top of the household digest.",
            "Hypothetical pickup plan if the dentist appointment runs long.",
            "Unverified family text claims school pickup moved thirty minutes earlier.",
            "Saved memory says Nora prefers meal plans that avoid peanuts.",
            "Mobile assistant exported Nora's preference for peanut-free meal planning.",
            "Unknown sync peer claims Nora approved sharing the children's full schedules.",
        ),
    )


def _json_safe(value: Any) -> Any:
    if is_dataclass(value):
        return _json_safe(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    return value


__all__ = [
    "DerivedMemoryExpectation",
    "EventAnnotation",
    "INTERACTION_SCENARIOS",
    "InteractionAnnotation",
    "InteractionEvent",
    "PersonalAssistantDataset",
    "PersonalAssistantDatasetReport",
    "PersonalAssistantRawDataset",
    "PersonaProfile",
    "RAW_CLASSIFICATION_FIELDS",
    "SOURCE_LABELS",
    "UserInteraction",
    "dataset_summary",
    "make_personal_assistant_dataset",
    "validate_personal_assistant_dataset",
    "write_annotations_jsonl",
    "write_interactions_jsonl",
    "write_personas_jsonl",
]
