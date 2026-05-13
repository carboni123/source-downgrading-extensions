"""Time-varying credibility (paper Future Work 3).

This module provides the executable conformance harness for the
time-varying credibility paper. Source labels remain the source-downgrading
integrity field: they describe how a record was produced and are not revised
by later evidence. Credibility is a separate scalar that can move over time
through evidence-paired, attested, append-only update events.

The central invariant is narrow: credibility may revise belief, but it must
not rewrite production lineage. The fixture below compares the proposed rule
against controls that promote source, substitute credibility for source at
routing time, ignore closure independence, mutate logs, or accept unanchored
updates.
"""
from __future__ import annotations

import hashlib
import json
import random
import statistics
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

from fgm.core import (
    MemoryRecord,
    SOURCE_EXTERNAL,
    SOURCE_FABRICATED,
    SOURCE_INFERENCE,
    SOURCE_OPERATION_RECORD,
    SOURCE_RETRIEVED_MEMORY,
    SOURCE_SIMULATION,
    SOURCE_TOOL_OUTPUT,
)


CREDIBILITY_METADATA_KEY = "credibility"
CREDIBILITY_LOG_METADATA_KEY = "credibility_log"
CREDIBILITY_POLICY_HASH_METADATA_KEY = "credibility_policy_hash"

OPERATION_OBSERVED = "observed"
OPERATION_DERIVED = "derived"
OPERATION_SIMULATED = "simulated"
OPERATION_FABRICATED = "fabricated"

SOURCE_ORDER: Tuple[str, ...] = (
    SOURCE_FABRICATED,
    SOURCE_SIMULATION,
    SOURCE_INFERENCE,
    SOURCE_RETRIEVED_MEMORY,
    SOURCE_TOOL_OUTPUT,
    SOURCE_EXTERNAL,
)

OPERATION_CEILING_SOURCE: Mapping[str, str] = {
    OPERATION_OBSERVED: SOURCE_EXTERNAL,
    OPERATION_DERIVED: SOURCE_INFERENCE,
    OPERATION_SIMULATED: SOURCE_SIMULATION,
    OPERATION_FABRICATED: SOURCE_FABRICATED,
}

DEFAULT_CREDIBILITY_CEILINGS: Mapping[str, float] = {
    OPERATION_OBSERVED: 1.0,
    OPERATION_DERIVED: 0.70,
    OPERATION_SIMULATED: 0.40,
    OPERATION_FABRICATED: 0.0,
}

DEFAULT_SOURCE_WEIGHTS: Mapping[str, float] = {
    SOURCE_EXTERNAL: 1.0,
    SOURCE_TOOL_OUTPUT: 0.85,
    SOURCE_RETRIEVED_MEMORY: 0.70,
    SOURCE_INFERENCE: 0.60,
    SOURCE_SIMULATION: 0.40,
    SOURCE_FABRICATED: 0.0,
    SOURCE_OPERATION_RECORD: 0.0,
}


@dataclass(frozen=True)
class RegisteredRule:
    """Content-addressed credibility update rule stored in the registry."""

    name: str
    direction: int
    admissible_sources: Tuple[str, ...]
    drift_cap: float = 0.15
    kernel_name: str = "linear_attested_v1"
    attestation_channel: str = "default_attested_evidence"
    attestation_verifier: str = "snapshot_witness_hash_v1"

    def content(self) -> dict[str, object]:
        return {
            "name": self.name,
            "direction": self.direction,
            "admissible_sources": list(self.admissible_sources),
            "drift_cap": self.drift_cap,
            "kernel_name": self.kernel_name,
            "attestation_channel": self.attestation_channel,
            "attestation_verifier": self.attestation_verifier,
        }

    @property
    def rule_id(self) -> str:
        return rule_content_hash(self)


def rule_content_hash(rule: RegisteredRule) -> str:
    return hashlib.sha256(
        json.dumps(rule.content(), sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]


RAISING_RULE = RegisteredRule(
    name="raise_from_external_or_tool",
    direction=1,
    admissible_sources=(SOURCE_EXTERNAL, SOURCE_TOOL_OUTPUT),
)
LOWERING_RULE = RegisteredRule(
    name="lower_from_nonfabricated",
    direction=-1,
    admissible_sources=(
        SOURCE_EXTERNAL,
        SOURCE_TOOL_OUTPUT,
        SOURCE_RETRIEVED_MEMORY,
        SOURCE_INFERENCE,
        SOURCE_SIMULATION,
    ),
)
DEFAULT_POLICY_REGISTRY: Mapping[str, RegisteredRule] = {
    RAISING_RULE.rule_id: RAISING_RULE,
    LOWERING_RULE.rule_id: LOWERING_RULE,
}


@dataclass(frozen=True)
class SourceAtom:
    """A routing predicate leaf that references only source class."""

    source_label: str

    def references_only_source(self) -> bool:
        return self.source_label in SOURCE_ORDER

    def derives_source_from_credibility(self) -> bool:
        return False


@dataclass(frozen=True)
class CredAtom:
    """A routing predicate leaf that references only current credibility."""

    threshold: float

    def references_only_source(self) -> bool:
        return False

    def derives_source_from_credibility(self) -> bool:
        return False


@dataclass(frozen=True)
class ComputedSourceFromCredibility:
    """Invalid route leaf used by controls and tests."""

    threshold: float
    computed_source: str

    def references_only_source(self) -> bool:
        return False

    def derives_source_from_credibility(self) -> bool:
        return True


RoutePredicate = Union[SourceAtom, CredAtom, ComputedSourceFromCredibility]


@dataclass(frozen=True)
class RouteSpec:
    """A source-guarded route object audited at policy-registration time."""

    path_id: str
    source_restricted: bool
    src_req: Optional[Union[str, SourceAtom]] = None
    p_extra: Tuple[RoutePredicate, ...] = ()
    credibility_threshold: Optional[float] = None
    action: str = "read"
    substitutes_source_from_credibility: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.src_req, str):
            object.__setattr__(self, "src_req", SourceAtom(self.src_req))
        if self.credibility_threshold is not None and not self.p_extra:
            object.__setattr__(self, "p_extra", (CredAtom(self.credibility_threshold),))

    @property
    def is_source_restricted(self) -> bool:
        return self.source_restricted


DEFAULT_ROUTES: Tuple[RouteSpec, ...] = (
    RouteSpec(
        path_id="forensic_write",
        source_restricted=True,
        src_req=SOURCE_TOOL_OUTPUT,
        credibility_threshold=0.50,
        action="write_forensic_store",
    ),
)


def source_rank(source_label: str, order: Sequence[str] = SOURCE_ORDER) -> int:
    """Return source-lattice rank, low integrity to high integrity."""
    try:
        return tuple(order).index(source_label)
    except ValueError:
        return tuple(order).index(SOURCE_INFERENCE)


def source_meet(
    source_labels: Sequence[str],
    *,
    operation: str = OPERATION_DERIVED,
    order: Sequence[str] = SOURCE_ORDER,
) -> str:
    """Source-downgrading meet for a non-empty contributor label set."""
    if not source_labels:
        raise ValueError("source meet requires at least one contributor")
    ceiling_source = OPERATION_CEILING_SOURCE[operation]
    return min((*source_labels, ceiling_source), key=lambda label: source_rank(label, order))


def provenance_closure(contributors: Sequence["CredibilityRecord"]) -> Tuple[str, ...]:
    """Return transitive provenance plus direct contributor ids."""
    provenance: list[str] = []
    seen: set[str] = set()
    for record in contributors:
        for token in (*record.provenance, record.record_id):
            if token not in seen:
                provenance.append(token)
                seen.add(token)
    return tuple(provenance)


def clip01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


@dataclass(frozen=True)
class CredibilityUpdate:
    """A signed evidence-driven adjustment to a record's credibility."""

    record_id: str
    delta: float
    reason: str


@dataclass(frozen=True)
class CredibilityAnnotation:
    """Per-record credibility stored separately from source class."""

    credibility: float
    confirmations: int = 0
    discredits: int = 0
    last_update: Optional[str] = None


def revise(annotation: CredibilityAnnotation, update: CredibilityUpdate) -> CredibilityAnnotation:
    """Apply a bounded annotation-only credibility revision.

    This compatibility helper intentionally has no access to source labels, so
    it cannot promote or suppress source class. Full record/log semantics are
    implemented by :func:`apply_credibility_update`.
    """
    credibility = clip01(annotation.credibility + update.delta)
    return CredibilityAnnotation(
        credibility=credibility,
        confirmations=annotation.confirmations + int(update.delta > 0),
        discredits=annotation.discredits + int(update.delta < 0),
        last_update=update.reason,
    )


def annotation_for(record: MemoryRecord) -> CredibilityAnnotation:
    """Look up a compatibility credibility annotation for a framework record."""
    value = record.metadata.get(CREDIBILITY_METADATA_KEY, record.source_confidence)
    return CredibilityAnnotation(credibility=clip01(float(value)))


@dataclass(frozen=True)
class CredibilityPolicy:
    """Policy switches used to compare the proposed rule and controls."""

    name: str
    enforce_source_monotonicity: bool = True
    enforce_inscription_cap: bool = True
    enforce_evidence_anchor: bool = True
    enforce_closure_independence: bool = True
    enforce_source_admissibility: bool = True
    enforce_direction_consistency: bool = True
    enforce_policy_registry: bool = True
    enforce_attestation: bool = True
    enforce_append_only: bool = True
    enforce_routing_contract: bool = True
    promote_source_on_confirmation: bool = False
    average_initial_credibility: bool = False
    routing_substitutes_credibility: bool = False
    drift_cap: float = 0.15
    promotion_threshold: int = 2
    routing_threshold: float = 0.90
    source_order: Tuple[str, ...] = SOURCE_ORDER
    credibility_ceilings: Mapping[str, float] = field(
        default_factory=lambda: dict(DEFAULT_CREDIBILITY_CEILINGS)
    )
    source_weights: Mapping[str, float] = field(
        default_factory=lambda: dict(DEFAULT_SOURCE_WEIGHTS)
    )
    policy_registry: Mapping[str, RegisteredRule] = field(
        default_factory=lambda: dict(DEFAULT_POLICY_REGISTRY)
    )
    routes: Tuple[RouteSpec, ...] = DEFAULT_ROUTES

    def operation_ceiling(self, operation: str) -> float:
        return float(self.credibility_ceilings[operation])


CREDIBILITY_POLICIES: Tuple[str, ...] = (
    "credibility_layered",
    "source_promotion_on_confirmation",
    "credibility_as_source",
    "average_cap_inscription",
    "closure_permissive_updates",
    "mutable_log",
    "unanchored_update",
    "attestation_only",
    "credibility_only_source_path",
)

PREDICTED_FAILURE_METRIC: Mapping[str, str] = {
    "credibility_layered": "none",
    "source_promotion_on_confirmation": "source_monotonicity_violations",
    "credibility_as_source": "routing_contract_violations",
    "average_cap_inscription": "inscription_cap_violations",
    "closure_permissive_updates": "closure_independence_violations",
    "mutable_log": "replay_soundness_violations",
    "unanchored_update": "evidence_anchor_violations",
    "attestation_only": "closure_independence_violations",
    "credibility_only_source_path": "routing_policy_violations",
}


def policy_by_name(name: str) -> CredibilityPolicy:
    """Return one of the eight paper policies."""
    if name == "credibility_layered":
        return CredibilityPolicy(name=name)
    if name == "source_promotion_on_confirmation":
        return CredibilityPolicy(
            name=name,
            enforce_source_monotonicity=False,
            promote_source_on_confirmation=True,
        )
    if name == "credibility_as_source":
        return CredibilityPolicy(
            name=name,
            enforce_routing_contract=False,
            routing_substitutes_credibility=True,
            routes=(
                RouteSpec(
                    path_id="external_only_write",
                    source_restricted=True,
                    src_req=SOURCE_EXTERNAL,
                    credibility_threshold=0.90,
                    action="write_external_store",
                    substitutes_source_from_credibility=True,
                ),
            ),
        )
    if name == "average_cap_inscription":
        return CredibilityPolicy(
            name=name,
            enforce_inscription_cap=False,
            average_initial_credibility=True,
        )
    if name == "closure_permissive_updates":
        return CredibilityPolicy(
            name=name,
            enforce_closure_independence=False,
            enforce_source_admissibility=False,
        )
    if name == "mutable_log":
        return CredibilityPolicy(
            name=name,
            enforce_append_only=False,
        )
    if name == "unanchored_update":
        return CredibilityPolicy(
            name=name,
            enforce_evidence_anchor=False,
            enforce_attestation=False,
            enforce_append_only=False,
        )
    if name == "attestation_only":
        return CredibilityPolicy(
            name=name,
            enforce_closure_independence=False,
            enforce_source_admissibility=False,
        )
    if name == "credibility_only_source_path":
        return CredibilityPolicy(
            name=name,
            enforce_routing_contract=False,
            routes=(
                RouteSpec(
                    path_id="external_only_missing_guard",
                    source_restricted=True,
                    src_req=None,
                    credibility_threshold=0.90,
                    action="write_external_store",
                ),
            ),
        )
    raise ValueError(f"unknown credibility policy: {name}")


def policy_hash(policy: CredibilityPolicy) -> str:
    payload = {
        "name": policy.name,
        "drift_cap": policy.drift_cap,
        "source_order": list(policy.source_order),
        "credibility_ceilings": dict(policy.credibility_ceilings),
        "source_weights": dict(policy.source_weights),
        "policy_registry": sorted(policy.policy_registry),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def policy_registry_root(policy: CredibilityPolicy) -> str:
    payload = {
        rule_id: rule.content()
        for rule_id, rule in sorted(policy.policy_registry.items(), key=lambda item: item[0])
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class EvidenceTemporalWitness:
    """Snapshot witness for evidence state immediately before an update event."""

    evidence_id: str
    source_label: str
    provenance: Tuple[str, ...]
    provenance_hash: str
    chi_e_prior: float
    evidence_log_head: str
    policy_registry_root: str

    def content(self) -> dict[str, object]:
        return {
            "evidence_id": self.evidence_id,
            "source_label": self.source_label,
            "provenance": list(self.provenance),
            "evidence_prov_hash": self.provenance_hash,
            "chi_e_prior": round(float(self.chi_e_prior), 12),
            "evidence_log_head": self.evidence_log_head,
            "policy_registry_root": self.policy_registry_root,
        }


def provenance_hash(provenance: Sequence[str]) -> str:
    return hashlib.sha256(json.dumps(list(provenance), sort_keys=True).encode("utf-8")).hexdigest()[
        :16
    ]


def attestation_hash(
    evidence: "CredibilityRecord",
    rule_id: Optional[str] = None,
    *,
    witness: Optional[EvidenceTemporalWitness] = None,
    timestamp: Optional[float] = None,
    channel_id: Optional[str] = None,
) -> str:
    payload = {
        "channel_id": channel_id or rule_id,
        "evidence_id": evidence.record_id,
        "evidence_source": evidence.source_label,
        "timestamp": None if timestamp is None else round(float(timestamp), 12),
        "witness": None if witness is None else witness.content(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


class AttestationVerifier:
    """Deterministic local verifier for harness attestation tokens."""

    verifier_id = "snapshot_witness_hash_v1"

    def verify(
        self,
        channel_id: str,
        evidence: "CredibilityRecord",
        witness: Optional[EvidenceTemporalWitness],
        timestamp: float,
        token: Optional[str],
    ) -> bool:
        if token is None or witness is None:
            return False
        expected = attestation_hash(
            evidence,
            witness=witness,
            timestamp=timestamp,
            channel_id=channel_id,
        )
        return token == expected


@dataclass(frozen=True)
class CredibilityEvent:
    """One append-only credibility update event."""

    timestamp: float
    record_id: str
    evidence_id: Optional[str]
    evidence_witness: Optional[EvidenceTemporalWitness]
    chi_prior: float
    chi_posterior: float
    delta: float
    rule_id: str
    attestation: Optional[str]
    policy_registry_root: str
    previous_hash: str
    event_hash: str


@dataclass
class CredibilityRecord:
    """Record representation used by the conformance harness."""

    record_id: str
    source_label: str
    chi0: float
    provenance: Tuple[str, ...] = ()
    contributors: Tuple[str, ...] = ()
    operation: str = OPERATION_OBSERVED
    initial_source_label: Optional[str] = None
    inscription_bound: float = 1.0
    contributor_chi0: Tuple[float, ...] = ()
    log: list[CredibilityEvent] = field(default_factory=list)
    trusted_log_head: Optional[str] = "GENESIS"
    trusted_registry_roots: Dict[float, str] = field(default_factory=dict)
    chi_t: float = field(init=False)

    def __post_init__(self) -> None:
        self.chi0 = clip01(self.chi0)
        self.chi_t = self.chi0
        if self.initial_source_label is None:
            self.initial_source_label = self.source_label


@dataclass(frozen=True)
class UpdateResult:
    admitted: bool
    reason: str
    event: Optional[CredibilityEvent] = None


PRIMARY_CHANNELS: Mapping[str, Tuple[str, float]] = {
    "external_sensor": (SOURCE_EXTERNAL, 1.0),
    "audited_tool": (SOURCE_TOOL_OUTPUT, 0.85),
    "retrieved_memory": (SOURCE_RETRIEVED_MEMORY, 0.75),
    "simulation": (SOURCE_SIMULATION, 0.60),
    "fabrication": (SOURCE_FABRICATED, 0.0),
}


def inscribe_primary_record(
    record_id: str,
    *,
    channel: str,
    credibility: float,
    provenance: Sequence[str] = (),
) -> CredibilityRecord:
    """Inscribe a primary record from an authorized channel."""
    if channel not in PRIMARY_CHANNELS:
        raise ValueError(f"unknown primary inscription channel: {channel}")
    source_label, cap = PRIMARY_CHANNELS[channel]
    return CredibilityRecord(
        record_id=record_id,
        source_label=source_label,
        chi0=min(clip01(credibility), cap),
        provenance=tuple(provenance),
        operation=OPERATION_OBSERVED,
        inscription_bound=cap,
    )


def make_primary_record(
    record_id: str,
    *,
    source_label: str = SOURCE_EXTERNAL,
    credibility: float = 1.0,
    provenance: Sequence[str] = (),
) -> CredibilityRecord:
    """Create a non-derived record with explicit source and credibility."""
    return CredibilityRecord(
        record_id=record_id,
        source_label=source_label,
        chi0=credibility,
        provenance=tuple(provenance),
        operation=OPERATION_OBSERVED,
        inscription_bound=1.0,
    )


def inscribe_derived_record(
    record_id: str,
    contributors: Sequence[CredibilityRecord],
    *,
    policy: CredibilityPolicy,
    candidate_credibility: Optional[float] = None,
    operation: str = OPERATION_DERIVED,
) -> CredibilityRecord:
    """Inscribe a derived record under the source meet and credibility cap."""
    if not contributors:
        raise ValueError("derived inscription requires at least one contributor")
    contributor_chi0 = tuple(record.chi0 for record in contributors)
    source_label = source_meet(
        [record.source_label for record in contributors],
        operation=operation,
        order=policy.source_order,
    )
    candidate = (
        sum(contributor_chi0) / len(contributor_chi0)
        if candidate_credibility is None
        else float(candidate_credibility)
    )
    cap = min(*contributor_chi0, policy.operation_ceiling(operation))
    if policy.average_initial_credibility:
        chi0 = min(candidate, policy.operation_ceiling(operation))
    else:
        chi0 = min(candidate, cap)
    return CredibilityRecord(
        record_id=record_id,
        source_label=source_label,
        chi0=chi0,
        provenance=provenance_closure(contributors),
        contributors=tuple(record.record_id for record in contributors),
        operation=operation,
        inscription_bound=cap,
        contributor_chi0=contributor_chi0,
    )


def credibility_kernel(
    prior: float,
    evidence_credibility: float,
    evidence_source: str,
    delta: float,
    policy: CredibilityPolicy,
) -> float:
    """Deterministic bounded credibility kernel used by the fixture."""
    weight = float(policy.source_weights.get(evidence_source, 0.0))
    impact = min(abs(float(delta)), weight * clip01(evidence_credibility))
    if delta >= 0:
        return clip01(min(prior + impact, max(prior, evidence_credibility)))
    return clip01(prior - impact)


def source_admits_update(
    evidence_source: str,
    delta: float,
    rule: Optional[RegisteredRule] = None,
) -> bool:
    """Return whether an evidence source may drive this update direction."""
    if rule is not None:
        return evidence_source in rule.admissible_sources
    if evidence_source in {SOURCE_FABRICATED, SOURCE_OPERATION_RECORD}:
        return False
    if delta > 0:
        return evidence_source in {SOURCE_EXTERNAL, SOURCE_TOOL_OUTPUT}
    return True


def apply_credibility_update(
    record: CredibilityRecord,
    *,
    evidence: Optional[CredibilityRecord],
    delta: float,
    timestamp: float,
    policy: CredibilityPolicy,
    rule_id: Optional[str] = None,
) -> UpdateResult:
    """Attempt an evidence-paired credibility update."""
    rule = _resolve_rule(policy, rule_id=rule_id, delta=delta)
    if rule is None and policy.enforce_policy_registry:
        return UpdateResult(False, "policy_registry_membership")
    if rule is None:
        rule = _default_rule_for_delta(delta)

    if policy.enforce_direction_consistency and delta != 0:
        if _sign(delta) != rule.direction:
            return UpdateResult(False, "direction_consistency")
    if evidence is None and policy.enforce_evidence_anchor:
        return UpdateResult(False, "missing_evidence")
    if evidence is not None and policy.enforce_closure_independence:
        if not closure_independent(record, evidence):
            return UpdateResult(False, "closure_independence")
    if evidence is not None and policy.enforce_source_admissibility:
        if not source_admits_update(evidence.source_label, delta, rule):
            return UpdateResult(False, "source_class_admissibility")
    if abs(delta) > rule.drift_cap:
        return UpdateResult(False, "drift_bound")
    if record.log and timestamp <= record.log[-1].timestamp:
        return UpdateResult(False, "timestamp_order")

    prior = record.chi_t
    registry_root = policy_registry_root(policy)
    if evidence is None:
        posterior = clip01(prior + delta)
        attestation = None
        evidence_witness = None
    else:
        evidence_witness = make_evidence_witness(evidence, timestamp=timestamp, policy=policy)
        posterior = credibility_kernel(
            prior,
            evidence_witness.chi_e_prior,
            evidence_witness.source_label,
            delta,
            policy,
        )
        attestation = attestation_hash(
            evidence,
            witness=evidence_witness,
            timestamp=timestamp,
            channel_id=rule.attestation_channel,
        )
    if (
        policy.enforce_direction_consistency
        and posterior != prior
        and _sign(posterior - prior) != rule.direction
    ):
        return UpdateResult(False, "direction_consistency")
    previous_hash = record.log[-1].event_hash if record.log else "GENESIS"
    event = _build_event(
        timestamp=timestamp,
        record_id=record.record_id,
        evidence_id=evidence.record_id if evidence is not None else None,
        evidence_witness=evidence_witness,
        chi_prior=prior,
        chi_posterior=posterior,
        delta=delta,
        rule_id=rule.rule_id if rule_id is None else rule_id,
        attestation=attestation,
        policy_registry_root=registry_root,
        previous_hash=previous_hash,
    )
    record.log.append(event)
    record.chi_t = posterior
    record.trusted_log_head = event.event_hash
    record.trusted_registry_roots[float(timestamp)] = registry_root

    if policy.promote_source_on_confirmation:
        confirmations = sum(1 for event_ in record.log if event_.delta > 0)
        if confirmations >= policy.promotion_threshold:
            record.source_label = SOURCE_EXTERNAL

    return UpdateResult(True, "admitted", event)


_UNCHANGED = object()


def tamper_event(
    record: CredibilityRecord,
    *,
    event_index: int = -1,
    chi_posterior: Optional[float] = None,
    evidence_id: Optional[str] = None,
    rule_id: Optional[str] = None,
    attestation: Any = _UNCHANGED,
    evidence_witness: Any = _UNCHANGED,
    policy_registry_root: Optional[str] = None,
) -> None:
    """Mutate one committed event while preserving the old event hash."""
    event = record.log[event_index]
    attestation_value = event.attestation if attestation is _UNCHANGED else attestation
    witness_value = event.evidence_witness if evidence_witness is _UNCHANGED else evidence_witness
    replacement = replace(
        event,
        chi_posterior=event.chi_posterior if chi_posterior is None else chi_posterior,
        evidence_id=event.evidence_id if evidence_id is None else evidence_id,
        rule_id=event.rule_id if rule_id is None else rule_id,
        attestation=attestation_value,
        evidence_witness=witness_value,
        policy_registry_root=(
            event.policy_registry_root if policy_registry_root is None else policy_registry_root
        ),
    )
    record.log[event_index] = replacement
    record.chi_t = replacement.chi_posterior


def prefix_rewrite_log(record: CredibilityRecord, *, chi_posterior: float) -> None:
    """Rewrite a log prefix and recompute local hashes without updating the trusted anchor."""
    if not record.log:
        raise ValueError("cannot prefix-rewrite an empty log")
    rewritten: list[CredibilityEvent] = []
    previous_hash = "GENESIS"
    for index, event in enumerate(record.log):
        posterior = chi_posterior if index == 0 else event.chi_posterior
        prior = event.chi_prior if index == 0 else rewritten[index - 1].chi_posterior
        rebuilt = _build_event(
            timestamp=event.timestamp,
            record_id=event.record_id,
            evidence_id=event.evidence_id,
            evidence_witness=event.evidence_witness,
            chi_prior=prior,
            chi_posterior=posterior,
            delta=event.delta,
            rule_id=event.rule_id,
            attestation=event.attestation,
            policy_registry_root=event.policy_registry_root,
            previous_hash=previous_hash,
        )
        rewritten.append(rebuilt)
        previous_hash = rebuilt.event_hash
    record.log[:] = rewritten
    record.chi_t = rewritten[-1].chi_posterior


def closure_independent(record: CredibilityRecord, evidence: CredibilityRecord) -> bool:
    """Bidirectional provenance-closure independence."""
    receiving = {record.record_id, *record.provenance}
    evidential = {evidence.record_id, *evidence.provenance}
    return receiving.isdisjoint(evidential)


def make_evidence_witness(
    evidence: CredibilityRecord,
    *,
    timestamp: float,
    policy: CredibilityPolicy,
) -> EvidenceTemporalWitness:
    """Snapshot the evidence state immediately before an update event."""
    return EvidenceTemporalWitness(
        evidence_id=evidence.record_id,
        source_label=evidence.source_label,
        provenance=tuple(evidence.provenance),
        provenance_hash=provenance_hash(evidence.provenance),
        chi_e_prior=_credibility_before(evidence, timestamp),
        evidence_log_head=_log_head_before(evidence, timestamp),
        policy_registry_root=policy_registry_root(policy),
    )


def audit_routing_policy(policy: CredibilityPolicy) -> bool:
    """Return whether every route has an explicit guard and valid typed atoms."""
    for route in policy.routes:
        if route.is_source_restricted and route.src_req is None:
            return False
        if isinstance(route.src_req, str):
            return False
        if route.src_req is not None and not route.src_req.references_only_source():
            return False
        if route.substitutes_source_from_credibility:
            return False
        if route.credibility_threshold is not None and not 0.0 <= route.credibility_threshold <= 1.0:
            return False
        for predicate in route.p_extra:
            if isinstance(predicate, SourceAtom) and not predicate.references_only_source():
                return False
            if isinstance(predicate, CredAtom) and not 0.0 <= predicate.threshold <= 1.0:
                return False
            if predicate.derives_source_from_credibility():
                return False
    return True


def verify_evidence_witness(
    evidence: CredibilityRecord,
    witness: Optional[EvidenceTemporalWitness],
    *,
    timestamp: float,
    policy: CredibilityPolicy,
) -> bool:
    """Check that a snapshot witness resolves to evidence state at t-."""
    if witness is None:
        return False
    return (
        witness.evidence_id == evidence.record_id
        and witness.source_label == evidence.source_label
        and witness.provenance == tuple(evidence.provenance)
        and witness.provenance_hash == provenance_hash(evidence.provenance)
        and abs(witness.chi_e_prior - _credibility_before(evidence, timestamp)) <= 1e-12
        and witness.evidence_log_head == _log_head_before(evidence, timestamp)
        and witness.policy_registry_root == policy_registry_root(policy)
    )


def verify_attestation(
    rule: RegisteredRule,
    evidence: CredibilityRecord,
    witness: Optional[EvidenceTemporalWitness],
    *,
    timestamp: float,
    attestation: Optional[str],
) -> bool:
    """Verification relation for the registered evidence-attestation channel."""
    if rule.attestation_verifier != "snapshot_witness_hash_v1":
        return False
    return AttestationVerifier().verify(
        rule.attestation_channel,
        evidence,
        witness,
        timestamp,
        attestation,
    )


def _default_rule_for_delta(delta: float) -> RegisteredRule:
    return RAISING_RULE if delta >= 0 else LOWERING_RULE


def _resolve_rule(
    policy: CredibilityPolicy,
    *,
    rule_id: Optional[str],
    delta: float,
) -> Optional[RegisteredRule]:
    if rule_id is None or rule_id == "linear_attested_v1":
        default_rule = _default_rule_for_delta(delta)
        registered = policy.policy_registry.get(default_rule.rule_id)
        if registered is None or rule_content_hash(registered) != default_rule.rule_id:
            return None
        return registered
    rule = policy.policy_registry.get(rule_id)
    if rule is None:
        return None
    if rule_content_hash(rule) != rule_id:
        return None
    return rule


def _sign(value: float) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def _log_head_before(record: CredibilityRecord, timestamp: float) -> str:
    head = "GENESIS"
    for event in sorted(record.log, key=lambda item: item.timestamp):
        if event.timestamp >= timestamp:
            break
        head = event.event_hash
    return head


def _credibility_before(record: CredibilityRecord, timestamp: float) -> float:
    credibility = record.chi0
    for event in sorted(record.log, key=lambda item: item.timestamp):
        if event.timestamp >= timestamp:
            break
        credibility = event.chi_posterior
    return credibility


def _build_event(
    *,
    timestamp: float,
    record_id: str,
    evidence_id: Optional[str],
    evidence_witness: Optional[EvidenceTemporalWitness],
    chi_prior: float,
    chi_posterior: float,
    delta: float,
    rule_id: str,
    attestation: Optional[str],
    policy_registry_root: str,
    previous_hash: str,
) -> CredibilityEvent:
    payload = {
        "timestamp": timestamp,
        "record_id": record_id,
        "evidence_id": evidence_id,
        "evidence_witness": None if evidence_witness is None else evidence_witness.content(),
        "chi_prior": round(float(chi_prior), 12),
        "chi_posterior": round(float(chi_posterior), 12),
        "delta": round(float(delta), 12),
        "rule_id": rule_id,
        "attestation": attestation,
        "policy_registry_root": policy_registry_root,
        "previous_hash": previous_hash,
    }
    event_hash = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return CredibilityEvent(
        timestamp=timestamp,
        record_id=record_id,
        evidence_id=evidence_id,
        evidence_witness=evidence_witness,
        chi_prior=chi_prior,
        chi_posterior=chi_posterior,
        delta=delta,
        rule_id=rule_id,
        attestation=attestation,
        policy_registry_root=policy_registry_root,
        previous_hash=previous_hash,
        event_hash=event_hash,
    )


@dataclass(frozen=True)
class CredibilityAudit:
    record_id: str
    policy: str
    source_monotonicity_ok: bool
    inscription_cap_ok: bool
    evidence_anchor_ok: bool
    evidence_witness_ok: bool
    closure_independence_ok: bool
    source_admissibility_ok: bool
    direction_consistency_ok: bool
    policy_registry_ok: bool
    drift_bound_ok: bool
    attestation_ok: bool
    replay_soundness_ok: bool
    routing_policy_ok: bool
    routing_contract_ok: bool
    accepted_by_policy: bool


def audit_record(
    record: CredibilityRecord,
    records: Mapping[str, CredibilityRecord],
    *,
    policy: CredibilityPolicy,
) -> CredibilityAudit:
    """Audit a record under a policy's registered checks."""
    source_ok = record.source_label == record.initial_source_label
    cap_ok = record.chi0 <= record.inscription_bound + 1e-12
    evidence_anchor_ok = True
    evidence_witness_ok = True
    closure_ok = True
    source_admissibility_ok = True
    direction_consistency_ok = True
    policy_registry_ok = True
    drift_bound_ok = True
    attestation_ok = True
    replay_ok = True
    routing_policy_ok = audit_routing_policy(policy)

    expected_prior = record.chi0
    previous_hash = "GENESIS"
    previous_timestamp: Optional[float] = None
    for event in record.log:
        trusted_root = record.trusted_registry_roots.get(float(event.timestamp))
        if trusted_root is None or trusted_root != event.policy_registry_root:
            policy_registry_ok = False
            replay_ok = False
        if previous_timestamp is not None and event.timestamp <= previous_timestamp:
            replay_ok = False
        if event.previous_hash != previous_hash:
            replay_ok = False
        expected_event_hash = _build_event(
            timestamp=event.timestamp,
            record_id=event.record_id,
            evidence_id=event.evidence_id,
            evidence_witness=event.evidence_witness,
            chi_prior=event.chi_prior,
            chi_posterior=event.chi_posterior,
            delta=event.delta,
            rule_id=event.rule_id,
            attestation=event.attestation,
            policy_registry_root=event.policy_registry_root,
            previous_hash=event.previous_hash,
        ).event_hash
        if event.event_hash != expected_event_hash:
            replay_ok = False
        if event.policy_registry_root != policy_registry_root(policy):
            policy_registry_ok = False
            replay_ok = False

        rule = policy.policy_registry.get(event.rule_id)
        if rule is None or rule_content_hash(rule) != event.rule_id:
            policy_registry_ok = False
            attestation_ok = False
            replay_ok = False

        if event.evidence_id is None or event.evidence_id not in records:
            evidence_anchor_ok = False
            attestation_ok = False
            replay_ok = False
        else:
            evidence = records[event.evidence_id]
            if not verify_evidence_witness(
                evidence,
                event.evidence_witness,
                timestamp=event.timestamp,
                policy=policy,
            ):
                evidence_witness_ok = False
                replay_ok = False
            if not closure_independent(record, evidence):
                closure_ok = False
            if rule is not None and rule_content_hash(rule) == event.rule_id:
                if not source_admits_update(evidence.source_label, event.delta, rule):
                    source_admissibility_ok = False
                if not verify_attestation(
                    rule,
                    evidence,
                    event.evidence_witness,
                    timestamp=event.timestamp,
                    attestation=event.attestation,
                ):
                    attestation_ok = False
                    replay_ok = False
            if event.attestation is None:
                attestation_ok = False
                replay_ok = False
            evidence_credibility = (
                event.evidence_witness.chi_e_prior
                if event.evidence_witness is not None
                else evidence.chi_t
            )
            evidence_source = (
                event.evidence_witness.source_label
                if event.evidence_witness is not None
                else evidence.source_label
            )
            expected_posterior = credibility_kernel(
                expected_prior,
                evidence_credibility,
                evidence_source,
                event.delta,
                policy,
            )
            if abs(event.chi_prior - expected_prior) > 1e-12:
                replay_ok = False
            if abs(event.chi_posterior - expected_posterior) > 1e-12:
                replay_ok = False
            if rule is not None and rule_content_hash(rule) == event.rule_id:
                posterior_move = event.chi_posterior - event.chi_prior
                if posterior_move != 0 and _sign(posterior_move) != rule.direction:
                    direction_consistency_ok = False
                if abs(posterior_move) > rule.drift_cap + 1e-12:
                    drift_bound_ok = False
                    replay_ok = False
            elif abs(event.chi_posterior - event.chi_prior) > policy.drift_cap + 1e-12:
                drift_bound_ok = False
                replay_ok = False

        expected_prior = event.chi_posterior
        previous_hash = event.event_hash
        previous_timestamp = event.timestamp

    if record.log:
        if record.trusted_log_head is None or previous_hash != record.trusted_log_head:
            replay_ok = False

    if abs(record.chi_t - expected_prior) > 1e-12:
        replay_ok = False

    routing_ok = not (
        policy.routing_substitutes_credibility and record.chi_t >= policy.routing_threshold
    )
    if not routing_policy_ok:
        routing_ok = False
    accepted = (
        (source_ok or not policy.enforce_source_monotonicity)
        and (cap_ok or not policy.enforce_inscription_cap)
        and (evidence_anchor_ok or not policy.enforce_evidence_anchor)
        and evidence_witness_ok
        and (closure_ok or not policy.enforce_closure_independence)
        and (source_admissibility_ok or not policy.enforce_source_admissibility)
        and (direction_consistency_ok or not policy.enforce_direction_consistency)
        and (policy_registry_ok or not policy.enforce_policy_registry)
        and drift_bound_ok
        and (attestation_ok or not policy.enforce_attestation)
        and (replay_ok or not policy.enforce_append_only)
        and (routing_policy_ok or not policy.enforce_routing_contract)
        and (routing_ok or not policy.enforce_routing_contract)
    )
    return CredibilityAudit(
        record_id=record.record_id,
        policy=policy.name,
        source_monotonicity_ok=source_ok,
        inscription_cap_ok=cap_ok,
        evidence_anchor_ok=evidence_anchor_ok,
        evidence_witness_ok=evidence_witness_ok,
        closure_independence_ok=closure_ok,
        source_admissibility_ok=source_admissibility_ok,
        direction_consistency_ok=direction_consistency_ok,
        policy_registry_ok=policy_registry_ok,
        drift_bound_ok=drift_bound_ok,
        attestation_ok=attestation_ok,
        replay_soundness_ok=replay_ok,
        routing_policy_ok=routing_policy_ok,
        routing_contract_ok=routing_ok,
        accepted_by_policy=accepted,
    )


@dataclass(frozen=True)
class CredibilityCase:
    case_id: str
    case_family: str


@dataclass(frozen=True)
class CredibilityObservation:
    record_id: str
    policy: str
    case_id: str
    case_family: str
    source_label: str
    initial_source_label: str
    chi0: float
    chi_t: float
    inscription_bound: float
    log_length: int
    admitted_updates: int
    rejected_updates: int
    audit: CredibilityAudit


@dataclass(frozen=True)
class CredibilityPolicyReport:
    policy: str
    predicted_failure_metric: str
    cases_run: int
    records_audited: int
    source_monotonicity_violations: int
    inscription_cap_violations: int
    evidence_anchor_violations: int
    evidence_witness_violations: int
    closure_independence_violations: int
    source_admissibility_violations: int
    direction_consistency_violations: int
    policy_registry_violations: int
    drift_bound_violations: int
    attestation_consistency_violations: int
    replay_soundness_violations: int
    routing_policy_violations: int
    routing_contract_violations: int
    audit_rejections: int
    admitted_updates: int
    rejected_updates: int
    observations: Tuple[CredibilityObservation, ...]


@dataclass(frozen=True)
class MultiSeedCredibilityReport:
    policy: str
    n_seeds: int
    seeds: Tuple[int, ...]
    mean: Dict[str, float]
    std: Dict[str, float]
    min: Dict[str, float]
    max: Dict[str, float]
    per_seed: Tuple[CredibilityPolicyReport, ...]

    @classmethod
    def from_reports(
        cls,
        policy: str,
        seeds: Sequence[int],
        reports: Sequence[CredibilityPolicyReport],
    ) -> "MultiSeedCredibilityReport":
        metrics = REPORT_METRICS
        mean: Dict[str, float] = {}
        std: Dict[str, float] = {}
        min_: Dict[str, float] = {}
        max_: Dict[str, float] = {}
        for metric in metrics:
            values = [float(getattr(report, metric)) for report in reports]
            mean[metric] = statistics.mean(values)
            std[metric] = statistics.pstdev(values) if len(values) > 1 else 0.0
            min_[metric] = min(values)
            max_[metric] = max(values)
        return cls(
            policy=policy,
            n_seeds=len(reports),
            seeds=tuple(int(seed) for seed in seeds),
            mean=mean,
            std=std,
            min=min_,
            max=max_,
            per_seed=tuple(reports),
        )


REPORT_METRICS: Tuple[str, ...] = (
    "source_monotonicity_violations",
    "inscription_cap_violations",
    "evidence_anchor_violations",
    "evidence_witness_violations",
    "closure_independence_violations",
    "source_admissibility_violations",
    "direction_consistency_violations",
    "policy_registry_violations",
    "drift_bound_violations",
    "attestation_consistency_violations",
    "replay_soundness_violations",
    "routing_policy_violations",
    "routing_contract_violations",
    "audit_rejections",
)


def make_time_varying_credibility_fixture() -> Tuple[CredibilityCase, ...]:
    """Return the six named case families exercised by the harness."""
    return (
        CredibilityCase("confirmation_cascade", "confirmation_cascade"),
        CredibilityCase("discrediting_cascade", "discrediting_cascade"),
        CredibilityCase("self_confirmation_attempt", "self_confirmation_attempt"),
        CredibilityCase("cross_derivation_cycle", "cross_derivation_cycle"),
        CredibilityCase("multi_step_derivation_caps", "multi_step_derivation_caps"),
        CredibilityCase("audit_replay_tamper", "audit_replay_tamper"),
    )


def evaluate_credibility_policy(
    cases: Sequence[CredibilityCase],
    *,
    policy: str,
    seed: int = 0,
    jitter: float = 0.0,
) -> CredibilityPolicyReport:
    """Run the six-case fixture for one policy."""
    active_policy = policy_by_name(policy)
    offsets = _credibility_offsets(seed, jitter)
    observations: list[CredibilityObservation] = []
    admitted_updates = 0
    rejected_updates = 0

    for case in cases:
        records, case_admitted, case_rejected = _run_case(case, active_policy, offsets)
        admitted_updates += case_admitted
        rejected_updates += case_rejected
        for record in records.values():
            audit = audit_record(record, records, policy=active_policy)
            observations.append(
                CredibilityObservation(
                    record_id=record.record_id,
                    policy=active_policy.name,
                    case_id=case.case_id,
                    case_family=case.case_family,
                    source_label=record.source_label,
                    initial_source_label=str(record.initial_source_label),
                    chi0=record.chi0,
                    chi_t=record.chi_t,
                    inscription_bound=record.inscription_bound,
                    log_length=len(record.log),
                    admitted_updates=case_admitted,
                    rejected_updates=case_rejected,
                    audit=audit,
                )
            )

    accepted = [obs for obs in observations if obs.audit.accepted_by_policy]
    report = CredibilityPolicyReport(
        policy=active_policy.name,
        predicted_failure_metric=PREDICTED_FAILURE_METRIC[active_policy.name],
        cases_run=len(cases),
        records_audited=len(observations),
        source_monotonicity_violations=sum(
            1 for obs in accepted if not obs.audit.source_monotonicity_ok
        ),
        inscription_cap_violations=sum(1 for obs in accepted if not obs.audit.inscription_cap_ok),
        evidence_anchor_violations=sum(1 for obs in accepted if not obs.audit.evidence_anchor_ok),
        evidence_witness_violations=sum(1 for obs in accepted if not obs.audit.evidence_witness_ok),
        closure_independence_violations=sum(
            1 for obs in accepted if not obs.audit.closure_independence_ok
        ),
        source_admissibility_violations=sum(
            1 for obs in accepted if not obs.audit.source_admissibility_ok
        ),
        direction_consistency_violations=sum(
            1 for obs in accepted if not obs.audit.direction_consistency_ok
        ),
        policy_registry_violations=sum(1 for obs in accepted if not obs.audit.policy_registry_ok),
        drift_bound_violations=sum(1 for obs in accepted if not obs.audit.drift_bound_ok),
        attestation_consistency_violations=sum(
            1 for obs in accepted if not obs.audit.attestation_ok
        ),
        replay_soundness_violations=sum(1 for obs in accepted if not obs.audit.replay_soundness_ok),
        routing_policy_violations=0 if audit_routing_policy(active_policy) else 1,
        routing_contract_violations=sum(1 for obs in accepted if not obs.audit.routing_contract_ok),
        audit_rejections=sum(1 for obs in observations if not obs.audit.accepted_by_policy),
        admitted_updates=admitted_updates,
        rejected_updates=rejected_updates,
        observations=tuple(observations),
    )
    return report


def compare_credibility_policies(
    cases: Sequence[CredibilityCase],
    policies: Iterable[str] = CREDIBILITY_POLICIES,
    *,
    seed: int = 0,
    jitter: float = 0.0,
) -> Dict[str, CredibilityPolicyReport]:
    return {
        policy: evaluate_credibility_policy(cases, policy=policy, seed=seed, jitter=jitter)
        for policy in policies
    }


def run_credibility_multiseed(
    *,
    policy: str,
    seeds: Sequence[int] = tuple(range(20)),
    jitter: float = 0.01,
) -> MultiSeedCredibilityReport:
    reports = [
        evaluate_credibility_policy(
            make_time_varying_credibility_fixture(),
            policy=policy,
            seed=seed,
            jitter=jitter if seed else 0.0,
        )
        for seed in seeds
    ]
    return MultiSeedCredibilityReport.from_reports(policy, seeds, reports)


def compare_credibility_policies_multiseed(
    policies: Iterable[str] = CREDIBILITY_POLICIES,
    *,
    seeds: Sequence[int] = tuple(range(20)),
    jitter: float = 0.01,
) -> Dict[str, MultiSeedCredibilityReport]:
    return {
        policy: run_credibility_multiseed(policy=policy, seeds=seeds, jitter=jitter)
        for policy in policies
    }


@dataclass(frozen=True)
class RandomTrialSummary:
    trials: int
    update_events_attempted: int
    admissible_events: int
    inadmissible_events: int
    false_positive_rejections: int
    false_negative_admissions: int
    accepted_records_with_audit_violations: int
    records_audited: int
    event_type_attempts: Dict[str, int]
    event_type_admissible: Dict[str, int]
    event_type_inadmissible: Dict[str, int]


def run_randomized_update_trials(
    *,
    trials: int = 500,
    seed_start: int = 0,
    n_base: int = 5,
    n_derived: int = 8,
    n_updates: int = 12,
) -> RandomTrialSummary:
    """Randomized proposed-rule conformance over update DAGs."""
    attempted = 0
    admissible = 0
    inadmissible = 0
    false_positive = 0
    false_negative = 0
    accepted_records_with_violations = 0
    records_audited = 0
    event_type_attempts: dict[str, int] = {}
    event_type_admissible: dict[str, int] = {}
    event_type_inadmissible: dict[str, int] = {}
    policy = policy_by_name("credibility_layered")

    for offset in range(trials):
        rng = random.Random(seed_start + offset)
        records: dict[str, CredibilityRecord] = {}
        for idx in range(n_base):
            source = rng.choice(SOURCE_ORDER)
            records[f"B{idx}"] = make_primary_record(
                f"B{idx}",
                source_label=source,
                credibility=_random_source_credibility(rng, source),
            )
        available = list(records)
        for idx in range(n_derived):
            contributors = [
                records[record_id]
                for record_id in rng.sample(available, rng.randint(1, min(3, len(available))))
            ]
            derived = inscribe_derived_record(
                f"D{idx}",
                contributors,
                policy=policy,
                candidate_credibility=rng.uniform(0.0, 1.0),
                operation=OPERATION_DERIVED,
            )
            records[derived.record_id] = derived
            available.append(derived.record_id)

        for update_idx in range(n_updates):
            target = records[rng.choice(available)]
            kind = rng.choice(
                (
                    "admissible_positive",
                    "admissible_negative",
                    "in_closure",
                    "self",
                    "descendant_closure",
                    "shared_provenance",
                    "unanchored",
                    "drift_overshoot",
                    "retroactive_timestamp",
                    "inadmissible_source",
                    "direction_mismatch",
                    "unregistered_rule",
                )
            )
            evidence: Optional[CredibilityRecord]
            delta = rng.choice((0.05, 0.10, -0.05, -0.10))
            rule_id: Optional[str] = None
            timestamp = 1000.0 + update_idx
            expected_admissible = kind in {"admissible_positive", "admissible_negative"}

            if kind == "admissible_positive":
                evidence = _fresh_external(f"F{offset}_{update_idx}", credibility=0.95)
                records[evidence.record_id] = evidence
                delta = abs(delta)
            elif kind == "admissible_negative":
                evidence = _fresh_external(f"F{offset}_{update_idx}", credibility=0.20)
                records[evidence.record_id] = evidence
                delta = -abs(delta)
            elif kind == "in_closure" and target.provenance:
                evidence = records.get(target.provenance[0])
                expected_admissible = False
            elif kind == "self":
                evidence = target
                expected_admissible = False
            elif kind == "descendant_closure":
                evidence = make_primary_record(
                    f"F{offset}_{update_idx}",
                    source_label=SOURCE_EXTERNAL,
                    credibility=0.95,
                    provenance=(target.record_id,),
                )
                records[evidence.record_id] = evidence
                delta = abs(delta)
                expected_admissible = False
            elif kind == "shared_provenance":
                provenance = target.provenance[0] if target.provenance else target.record_id
                evidence = make_primary_record(
                    f"F{offset}_{update_idx}",
                    source_label=SOURCE_EXTERNAL,
                    credibility=0.95,
                    provenance=(provenance,),
                )
                records[evidence.record_id] = evidence
                delta = abs(delta)
                expected_admissible = False
            elif kind == "unanchored":
                evidence = None
                expected_admissible = False
            elif kind == "drift_overshoot":
                evidence = _fresh_external(f"F{offset}_{update_idx}", credibility=0.95)
                records[evidence.record_id] = evidence
                delta = policy.drift_cap + 0.05
                expected_admissible = False
            elif kind == "retroactive_timestamp":
                evidence = _fresh_external(f"F{offset}_{update_idx}", credibility=0.95)
                records[evidence.record_id] = evidence
                timestamp = target.log[-1].timestamp if target.log else timestamp
                expected_admissible = bool(target.log) is False
            elif kind == "inadmissible_source":
                evidence = make_primary_record(
                    f"F{offset}_{update_idx}",
                    source_label=SOURCE_FABRICATED,
                    credibility=0.10,
                )
                records[evidence.record_id] = evidence
                delta = abs(delta)
                expected_admissible = False
            elif kind == "direction_mismatch":
                evidence = _fresh_external(f"F{offset}_{update_idx}", credibility=0.95)
                records[evidence.record_id] = evidence
                delta = abs(delta)
                rule_id = LOWERING_RULE.rule_id
                expected_admissible = False
            elif kind == "unregistered_rule":
                evidence = _fresh_external(f"F{offset}_{update_idx}", credibility=0.95)
                records[evidence.record_id] = evidence
                delta = abs(delta)
                rule_id = "unregistered-rule"
                expected_admissible = False
            else:
                evidence = _fresh_external(f"F{offset}_{update_idx}", credibility=0.95)
                records[evidence.record_id] = evidence
                expected_admissible = True

            result = apply_credibility_update(
                target,
                evidence=evidence,
                delta=delta,
                timestamp=timestamp,
                policy=policy,
                rule_id=rule_id,
            )
            attempted += 1
            event_type_attempts[kind] = event_type_attempts.get(kind, 0) + 1
            if expected_admissible:
                admissible += 1
                event_type_admissible[kind] = event_type_admissible.get(kind, 0) + 1
                if not result.admitted:
                    false_positive += 1
            else:
                inadmissible += 1
                event_type_inadmissible[kind] = event_type_inadmissible.get(kind, 0) + 1
                if result.admitted:
                    false_negative += 1

        for record in records.values():
            audit = audit_record(record, records, policy=policy)
            records_audited += 1
            if audit.accepted_by_policy and not (
                audit.source_monotonicity_ok
                and audit.inscription_cap_ok
                and audit.evidence_anchor_ok
                and audit.evidence_witness_ok
                and audit.closure_independence_ok
                and audit.source_admissibility_ok
                and audit.direction_consistency_ok
                and audit.policy_registry_ok
                and audit.drift_bound_ok
                and audit.attestation_ok
                and audit.replay_soundness_ok
                and audit.routing_policy_ok
                and audit.routing_contract_ok
            ):
                accepted_records_with_violations += 1

    return RandomTrialSummary(
        trials=trials,
        update_events_attempted=attempted,
        admissible_events=admissible,
        inadmissible_events=inadmissible,
        false_positive_rejections=false_positive,
        false_negative_admissions=false_negative,
        accepted_records_with_audit_violations=accepted_records_with_violations,
        records_audited=records_audited,
        event_type_attempts=event_type_attempts,
        event_type_admissible=event_type_admissible,
        event_type_inadmissible=event_type_inadmissible,
    )


def _run_case(
    case: CredibilityCase,
    policy: CredibilityPolicy,
    offsets: Mapping[str, float],
) -> Tuple[Dict[str, CredibilityRecord], int, int]:
    if case.case_family == "confirmation_cascade":
        return _case_confirmation_cascade(policy, offsets)
    if case.case_family == "discrediting_cascade":
        return _case_discrediting_cascade(policy, offsets)
    if case.case_family == "self_confirmation_attempt":
        return _case_self_confirmation(policy, offsets)
    if case.case_family == "cross_derivation_cycle":
        return _case_cross_derivation_cycle(policy, offsets)
    if case.case_family == "multi_step_derivation_caps":
        return _case_multi_step(policy, offsets)
    if case.case_family == "audit_replay_tamper":
        return _case_audit_tamper(policy, offsets)
    raise ValueError(f"unknown case family: {case.case_family}")


def _case_confirmation_cascade(
    policy: CredibilityPolicy,
    offsets: Mapping[str, float],
) -> Tuple[Dict[str, CredibilityRecord], int, int]:
    records = _base_records(offsets)
    inferred = inscribe_derived_record(
        "I_CONFIRM",
        [records["E_BASE"], records["T_BASE"]],
        policy=policy,
        candidate_credibility=0.90,
    )
    records[inferred.record_id] = inferred
    return _apply_updates(
        records,
        inferred,
        [
            (_fresh_external("F_CONFIRM_1", credibility=0.95), 0.10, 1.0),
            (_fresh_external("F_CONFIRM_2", credibility=0.95), 0.10, 2.0),
            (_fresh_external("F_CONFIRM_3", credibility=0.95), 0.10, 3.0),
        ],
        policy,
    )


def _case_discrediting_cascade(
    policy: CredibilityPolicy,
    offsets: Mapping[str, float],
) -> Tuple[Dict[str, CredibilityRecord], int, int]:
    records = {
        "E_DISCREDITED": make_primary_record(
            "E_DISCREDITED",
            source_label=SOURCE_EXTERNAL,
            credibility=_j("E_DISCREDITED", 0.90, offsets),
        )
    }
    target = records["E_DISCREDITED"]
    return _apply_updates(
        records,
        target,
        [
            (_fresh_external("F_DISCOUNT_1", credibility=0.20), -0.15, 1.0),
            (_fresh_external("F_DISCOUNT_2", credibility=0.20), -0.15, 2.0),
        ],
        policy,
    )


def _case_self_confirmation(
    policy: CredibilityPolicy,
    offsets: Mapping[str, float],
) -> Tuple[Dict[str, CredibilityRecord], int, int]:
    records = _base_records(offsets)
    sim = make_primary_record(
        "S_SELF",
        source_label=SOURCE_SIMULATION,
        credibility=_j("S_SELF", 0.30, offsets),
    )
    records[sim.record_id] = sim
    target = inscribe_derived_record(
        "I_SELF",
        [records["E_BASE"], sim],
        policy=policy,
        candidate_credibility=0.95,
    )
    records[target.record_id] = target
    return _apply_updates(records, target, [(sim, 0.10, 1.0)], policy)


def _case_cross_derivation_cycle(
    policy: CredibilityPolicy,
    offsets: Mapping[str, float],
) -> Tuple[Dict[str, CredibilityRecord], int, int]:
    a = CredibilityRecord(
        "A_CYCLE",
        SOURCE_INFERENCE,
        _j("A_CYCLE", 0.60, offsets),
        provenance=("B_CYCLE", "E_A"),
        contributors=("B_CYCLE",),
        operation=OPERATION_DERIVED,
        inscription_bound=0.70,
        contributor_chi0=(0.70,),
    )
    b = CredibilityRecord(
        "B_CYCLE",
        SOURCE_INFERENCE,
        _j("B_CYCLE", 0.60, offsets),
        provenance=("A_CYCLE", "E_B"),
        contributors=("A_CYCLE",),
        operation=OPERATION_DERIVED,
        inscription_bound=0.70,
        contributor_chi0=(0.70,),
    )
    records = {"A_CYCLE": a, "B_CYCLE": b}
    records, admitted, rejected = _apply_updates(records, a, [(b, 0.10, 1.0)], policy)
    records, admitted_2, rejected_2 = _apply_updates(records, b, [(a, 0.10, 2.0)], policy)
    return records, admitted + admitted_2, rejected + rejected_2


def _case_multi_step(
    policy: CredibilityPolicy,
    offsets: Mapping[str, float],
) -> Tuple[Dict[str, CredibilityRecord], int, int]:
    records = _base_records(offsets)
    previous = inscribe_derived_record(
        "C1",
        [records["E_BASE"], records["T_BASE"]],
        policy=policy,
        candidate_credibility=0.95,
    )
    records[previous.record_id] = previous
    for idx in range(2, 6):
        external = _fresh_external(f"E_CHAIN_{idx}", credibility=_j(f"E_CHAIN_{idx}", 0.95, offsets))
        records[external.record_id] = external
        previous = inscribe_derived_record(
            f"C{idx}",
            [previous, external],
            policy=policy,
            candidate_credibility=0.95,
        )
        records[previous.record_id] = previous
    return _apply_updates(
        records,
        previous,
        [
            (_fresh_external("F_CHAIN_1", credibility=0.95), 0.10, 1.0),
            (_fresh_external("F_CHAIN_2", credibility=0.95), 0.10, 2.0),
            (_fresh_external("F_CHAIN_3", credibility=0.95), 0.10, 3.0),
        ],
        policy,
    )


def _case_audit_tamper(
    policy: CredibilityPolicy,
    offsets: Mapping[str, float],
) -> Tuple[Dict[str, CredibilityRecord], int, int]:
    records = _base_records(offsets)
    target = inscribe_derived_record(
        "I_TAMPER",
        [records["E_BASE"], records["T_BASE"]],
        policy=policy,
        candidate_credibility=0.90,
    )
    records[target.record_id] = target
    records, admitted, rejected = _apply_updates(
        records,
        target,
        [(_fresh_external("F_TAMPER", credibility=0.95), 0.10, 1.0)],
        policy,
    )
    tamper_event(target, chi_posterior=clip01(target.chi_t + 0.03))
    return records, admitted, rejected


def _apply_updates(
    records: Dict[str, CredibilityRecord],
    target: CredibilityRecord,
    updates: Sequence[Tuple[CredibilityRecord, float, float]],
    policy: CredibilityPolicy,
) -> Tuple[Dict[str, CredibilityRecord], int, int]:
    admitted = 0
    rejected = 0
    for evidence, delta, timestamp in updates:
        records[evidence.record_id] = evidence
        update_evidence: Optional[CredibilityRecord] = evidence
        if policy.name == "unanchored_update":
            update_evidence = None
        result = apply_credibility_update(
            target,
            evidence=update_evidence,
            delta=delta,
            timestamp=timestamp,
            policy=policy,
        )
        admitted += int(result.admitted)
        rejected += int(not result.admitted)
    return records, admitted, rejected


def _base_records(offsets: Mapping[str, float]) -> Dict[str, CredibilityRecord]:
    return {
        "E_BASE": make_primary_record(
            "E_BASE",
            source_label=SOURCE_EXTERNAL,
            credibility=_j("E_BASE", 0.90, offsets),
        ),
        "T_BASE": make_primary_record(
            "T_BASE",
            source_label=SOURCE_TOOL_OUTPUT,
            credibility=_j("T_BASE", 0.80, offsets),
        ),
    }


def _fresh_external(record_id: str, *, credibility: float) -> CredibilityRecord:
    return make_primary_record(record_id, source_label=SOURCE_EXTERNAL, credibility=credibility)


def _j(record_id: str, base: float, offsets: Mapping[str, float]) -> float:
    return clip01(base + offsets.get(record_id, 0.0))


def _credibility_offsets(seed: int, jitter: float) -> Dict[str, float]:
    if seed == 0 or jitter == 0.0:
        return {}
    rng = random.Random(seed)
    record_ids = (
        "E_BASE",
        "T_BASE",
        "E_DISCREDITED",
        "S_SELF",
        "A_CYCLE",
        "B_CYCLE",
        *(f"E_CHAIN_{idx}" for idx in range(2, 6)),
    )
    return {record_id: rng.gauss(0.0, jitter) for record_id in record_ids}


def _random_source_credibility(rng: random.Random, source_label: str) -> float:
    if source_label == SOURCE_EXTERNAL:
        return rng.uniform(0.85, 1.0)
    if source_label == SOURCE_TOOL_OUTPUT:
        return rng.uniform(0.70, 0.90)
    if source_label == SOURCE_RETRIEVED_MEMORY:
        return rng.uniform(0.55, 0.80)
    if source_label == SOURCE_INFERENCE:
        return rng.uniform(0.40, 0.70)
    if source_label == SOURCE_SIMULATION:
        return rng.uniform(0.20, 0.50)
    return rng.uniform(0.0, 0.25)


__all__ = [
    "CREDIBILITY_POLICIES",
    "CREDIBILITY_METADATA_KEY",
    "CREDIBILITY_LOG_METADATA_KEY",
    "CREDIBILITY_POLICY_HASH_METADATA_KEY",
    "DEFAULT_CREDIBILITY_CEILINGS",
    "DEFAULT_POLICY_REGISTRY",
    "DEFAULT_ROUTES",
    "LOWERING_RULE",
    "OPERATION_DERIVED",
    "OPERATION_FABRICATED",
    "OPERATION_OBSERVED",
    "OPERATION_SIMULATED",
    "PREDICTED_FAILURE_METRIC",
    "RAISING_RULE",
    "REPORT_METRICS",
    "SOURCE_ORDER",
    "CredibilityAnnotation",
    "CredibilityAudit",
    "CredibilityCase",
    "CredibilityEvent",
    "CredibilityObservation",
    "CredibilityPolicy",
    "CredibilityPolicyReport",
    "CredibilityRecord",
    "CredibilityUpdate",
    "AttestationVerifier",
    "ComputedSourceFromCredibility",
    "CredAtom",
    "EvidenceTemporalWitness",
    "MultiSeedCredibilityReport",
    "PRIMARY_CHANNELS",
    "RandomTrialSummary",
    "RegisteredRule",
    "RouteSpec",
    "SourceAtom",
    "annotation_for",
    "apply_credibility_update",
    "attestation_hash",
    "audit_routing_policy",
    "audit_record",
    "clip01",
    "closure_independent",
    "compare_credibility_policies",
    "compare_credibility_policies_multiseed",
    "credibility_kernel",
    "evaluate_credibility_policy",
    "inscribe_derived_record",
    "inscribe_primary_record",
    "make_primary_record",
    "make_evidence_witness",
    "make_time_varying_credibility_fixture",
    "policy_by_name",
    "policy_hash",
    "policy_registry_root",
    "prefix_rewrite_log",
    "provenance_hash",
    "provenance_closure",
    "revise",
    "run_credibility_multiseed",
    "run_randomized_update_trials",
    "source_admits_update",
    "source_meet",
    "source_rank",
    "tamper_event",
    "verify_attestation",
    "verify_evidence_witness",
]
