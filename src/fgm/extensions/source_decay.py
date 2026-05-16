"""Source decay: witness-loss demotion for source-downgraded memory.

This module is the executable conformance slice for the source-decay
extension.  Source downgrading governs the integrity meet at *derivation*
time; source decay governs a second meet at *witness-loss* time.  Both move
the source class downward only.

When the inscription witness for ``Source(r)`` can no longer be verified --
an attestation expires, an archive is lost, a provenance closure is corrupted
-- the record is not deleted.  Its content and credibility persist; only the
source class it may legally route as is demoted, by an attested decay event
appended to an anchored decay log.

The operation enforces six specification invariants:

* downward-only source movement (never upward, never horizontal);
* credibility persistence (decay carries chi, it does not revise it);
* provenance extension (decay is a kind of derivation);
* decay-event integrity (signed, attested, append-only);
* witness-loss justification (reason and witness state must agree with the
  chosen post-decay class);
* no laundering by decay (decay cannot be used to escape a class).

The fixture is deterministic and dependency-free; it uses HMAC-SHA256
authenticators from the standard library as a stand-in for deployment
signatures, exactly as the label-transport fixture does.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import random
import statistics
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

from fgm.core import (
    MemoryRecord,
    SOURCE_EXTERNAL,
    SOURCE_FABRICATED,
    SOURCE_INFERENCE,
    SOURCE_RETRIEVED_MEMORY,
    SOURCE_SIMULATION,
    SOURCE_TOOL_OUTPUT,
    hash_embed,
)
from fgm.extensions.per_record_valuation import (
    DEFAULT_CLASS_INTERVALS,
    TAU_METADATA_KEY,
    ClassInterval,
    trust_rank,
)


CREDIBILITY_METADATA_KEY = "credibility"
DECAY_METADATA_KEY = "source_decay"
DEFAULT_DECAY_POLICY_ID = "source-decay-policy-v1"

SOURCE_ORDER: Tuple[str, ...] = (
    SOURCE_FABRICATED,
    SOURCE_SIMULATION,
    SOURCE_INFERENCE,
    SOURCE_RETRIEVED_MEMORY,
    SOURCE_TOOL_OUTPUT,
    SOURCE_EXTERNAL,
)

# Registered triggers for a decay event. A reason outside this set is a
# witness-loss-justification failure (invariant 5).
DECAY_REASONS: Tuple[str, ...] = (
    "witness_corruption",
    "attestation_expiry",
    "archive_loss",
    "policy_revocation",
    "temporal_decay",
)

# What is still witnessable about the pre-decay source. The witness state is
# the load-bearing safety field of a decay event: it fixes the highest class
# the record may legally decay to, independent of the operator's chosen
# target. The five states form a descending taxonomy of surviving witness.
WITNESS_RECALL = "recall_witnessed"
WITNESS_INVOCATION_TRACE = "invocation_trace"
WITNESS_CONTENT_ONLY = "content_only"
WITNESS_SEMANTIC_RESIDUE = "semantic_residue"
WITNESS_SYNTHETIC_RECONSTRUCTION = "synthetic_reconstruction"

# Maps each witness state to the highest admissible post-decay class. A
# recall-type witness (generic recall or a surviving tool-invocation trace)
# caps at retrieved-memory; content with no route caps at inference; a bare
# semantic residue caps at simulation; a record reconstructed from fragments
# caps at fabricated. A stricter deployment may register a lower ceiling for
# ``invocation_trace`` (for example inference); it may never register a
# higher one.
DEFAULT_WITNESS_CEILING: Mapping[str, str] = {
    WITNESS_RECALL: SOURCE_RETRIEVED_MEMORY,
    WITNESS_INVOCATION_TRACE: SOURCE_RETRIEVED_MEMORY,
    WITNESS_CONTENT_ONLY: SOURCE_INFERENCE,
    WITNESS_SEMANTIC_RESIDUE: SOURCE_SIMULATION,
    WITNESS_SYNTHETIC_RECONSTRUCTION: SOURCE_FABRICATED,
}

DEFAULT_ATTESTATION_KEYS: Mapping[str, str] = {
    "decay_authority": "decay-authority-fixture-key",
    "operator": "operator-fixture-key",
}


def stable_hash(payload: Any) -> str:
    """Return a stable SHA-256 hash for a JSON-compatible payload."""
    canonical = json.dumps(_json_safe(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DecayEvent:
    """An attested witness-loss event demoting one record's source class."""

    timestamp: float
    pre_record_id: str
    source_pre: str
    source_post: str
    reason: str
    witness_state: str
    authority: str
    prior_log_head: str = ""
    attestation: str = ""

    def with_attestation(self, attestation: str) -> "DecayEvent":
        return replace(self, attestation=attestation)


@dataclass(frozen=True)
class DecayPolicy:
    """How a local agent admits and audits inbound decay events."""

    class_intervals: Mapping[str, ClassInterval] = field(
        default_factory=lambda: dict(DEFAULT_CLASS_INTERVALS)
    )
    witness_ceiling: Mapping[str, str] = field(
        default_factory=lambda: dict(DEFAULT_WITNESS_CEILING)
    )
    attestation_keys: Mapping[str, str] = field(
        default_factory=lambda: dict(DEFAULT_ATTESTATION_KEYS)
    )
    allow_reasons: Tuple[str, ...] = DECAY_REASONS
    decay_policy_id: str = DEFAULT_DECAY_POLICY_ID
    # Conformance toggles -- the proposed rule has every guard enabled; the
    # negative controls disable exactly one.
    enforce_downward_only: bool = True
    enforce_credibility_persistence: bool = True
    enforce_provenance_extension: bool = True
    enforce_event_integrity: bool = True
    enforce_witness_justification: bool = True

    @property
    def policy_hash(self) -> str:
        return stable_hash(
            {
                "class_intervals": {
                    label: [iv.low, iv.high]
                    for label, iv in sorted(self.class_intervals.items())
                },
                "witness_ceiling": dict(sorted(self.witness_ceiling.items())),
                "allow_reasons": list(self.allow_reasons),
                "decay_policy_id": self.decay_policy_id,
            }
        )


@dataclass(frozen=True)
class DecayAudit:
    """Replayable verdict for one decay attempt."""

    accepted: bool
    reason: str
    downward_only_ok: bool
    no_laundering_ok: bool
    credibility_persistence_ok: bool
    provenance_extension_ok: bool
    event_integrity_ok: bool
    witness_justification_ok: bool
    scalar_reclip_ok: bool
    source_post: Optional[str] = None
    tau_post: Optional[float] = None
    decay_log_head: Optional[str] = None


@dataclass(frozen=True)
class DecayResult:
    """Result of applying one decay event under one policy."""

    record: Optional[MemoryRecord]
    audit: DecayAudit


@dataclass(frozen=True)
class SourceDecayCase:
    case_id: str
    case_family: str
    record: MemoryRecord
    event: DecayEvent
    policy: DecayPolicy
    expected_accept: bool


def canonical_decay_payload(event: DecayEvent) -> str:
    """Canonical serialization of a decay event, excluding the attestation."""
    payload = {
        "timestamp": event.timestamp,
        "pre_record_id": event.pre_record_id,
        "source_pre": event.source_pre,
        "source_post": event.source_post,
        "reason": event.reason,
        "witness_state": event.witness_state,
        "authority": event.authority,
        "prior_log_head": event.prior_log_head,
    }
    return json.dumps(_json_safe(payload), sort_keys=True, separators=(",", ":"))


def attest_decay(event: DecayEvent, signing_key: str) -> str:
    """Return the fixture authenticator for a decay event."""
    return hmac.new(
        signing_key.encode("utf-8"),
        canonical_decay_payload(event).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def verify_decay_attestation(event: DecayEvent, policy: DecayPolicy) -> bool:
    """Verify a decay event's attestation against the policy key registry."""
    signing_key = policy.attestation_keys.get(event.authority)
    if signing_key is None:
        return False
    expected = attest_decay(event, signing_key)
    return hmac.compare_digest(expected, event.attestation)


def decay_event_id(event: DecayEvent) -> str:
    """Content hash of a fully-attested decay event."""
    return stable_hash(
        {
            "payload": json.loads(canonical_decay_payload(event)),
            "attestation": event.attestation,
        }
    )


def decay_log_head(event: DecayEvent) -> str:
    """Anchored append-only decay-log head after committing ``event``."""
    return stable_hash(
        {"prior": event.prior_log_head, "event": decay_event_id(event)}
    )


def record_tau(record: MemoryRecord) -> float:
    """Read a record's scalar source-integrity value."""
    value = record.metadata.get(TAU_METADATA_KEY, record.source_confidence)
    return float(value)


def record_credibility(record: MemoryRecord) -> float:
    """Read a record's time-varying credibility scalar.

    The decay operation never revises this value; it carries it unchanged.
    In a deployment it links to the credibility-log head of the
    time-varying-credibility layer rather than a bare scalar.
    """
    return float(record.metadata.get(CREDIBILITY_METADATA_KEY, 1.0))


def decay(pre_record: MemoryRecord, event: DecayEvent, policy: DecayPolicy) -> DecayResult:
    """Apply a witness-loss decay event, producing a demoted local record.

    Returns a :class:`DecayResult` whose record is ``None`` when the event
    fails a hard invariant. The decayed record keeps its content, carries its
    credibility, extends its provenance, and is re-inscribed at the lower
    class with its scalar re-clipped to the post-decay interval.
    """
    pre_rank = trust_rank(event.source_pre)
    post_rank = trust_rank(event.source_post)

    id_match = event.pre_record_id == pre_record.record_id
    source_match = event.source_pre == pre_record.source_label
    downward_only_ok = post_rank < pre_rank
    no_laundering_ok = downward_only_ok and event.source_post != event.source_pre
    reason_ok = event.reason in policy.allow_reasons
    ceiling = policy.witness_ceiling.get(event.witness_state)
    witness_justification_ok = (
        reason_ok
        and ceiling is not None
        and post_rank <= trust_rank(ceiling)
    )
    event_integrity_ok = verify_decay_attestation(event, policy)

    hard_failure = _hard_failure(
        policy,
        id_match=id_match,
        source_match=source_match,
        pre_rank=pre_rank,
        post_rank=post_rank,
        witness_justification_ok=witness_justification_ok,
        event_integrity_ok=event_integrity_ok,
    )
    if hard_failure is not None:
        return DecayResult(
            None,
            DecayAudit(
                accepted=False,
                reason=hard_failure,
                downward_only_ok=downward_only_ok,
                no_laundering_ok=no_laundering_ok,
                credibility_persistence_ok=False,
                provenance_extension_ok=False,
                event_integrity_ok=event_integrity_ok,
                witness_justification_ok=witness_justification_ok,
                scalar_reclip_ok=False,
            ),
        )

    interval = policy.class_intervals[event.source_post]
    pre_tau = record_tau(pre_record)
    tau_post = min(max(min(pre_tau, interval.high), interval.low), interval.high)
    credibility = record_credibility(pre_record)
    head = decay_log_head(event)

    metadata: Dict[str, Any] = dict(pre_record.metadata)
    metadata[TAU_METADATA_KEY] = tau_post
    metadata[CREDIBILITY_METADATA_KEY] = credibility
    metadata[DECAY_METADATA_KEY] = {
        "decayed_from": pre_record.record_id,
        "source_pre": event.source_pre,
        "reason": event.reason,
        "witness_state": event.witness_state,
        "event_id": decay_event_id(event),
        "decay_log_head": head,
    }
    post_record = replace(
        pre_record,
        record_id=f"decayed_{pre_record.record_id}_{decay_event_id(event)[:10]}",
        source_label=event.source_post,
        source_confidence=tau_post,
        provenance=tuple(
            dict.fromkeys((*pre_record.provenance, pre_record.record_id))
        ),
        metadata=metadata,
    )
    audit = audit_decayed_record(post_record, pre_record, event, policy)
    return DecayResult(post_record if audit.accepted else None, audit)


def audit_decayed_record(
    post_record: MemoryRecord,
    pre_record: MemoryRecord,
    event: DecayEvent,
    policy: DecayPolicy,
) -> DecayAudit:
    """Replay every decay invariant against a decayed record."""
    pre_rank = trust_rank(event.source_pre)
    post_rank = trust_rank(post_record.source_label)

    downward_only_ok = post_rank < pre_rank
    no_laundering_ok = downward_only_ok and post_record.source_label != event.source_pre
    credibility_persistence_ok = (
        abs(record_credibility(post_record) - record_credibility(pre_record)) <= 1e-12
    )
    provenance_extension_ok = {
        *pre_record.provenance,
        pre_record.record_id,
    }.issubset(set(post_record.provenance))
    event_integrity_ok = verify_decay_attestation(event, policy)
    lt = post_record.metadata.get(DECAY_METADATA_KEY, {})
    event_integrity_ok = event_integrity_ok and lt.get("decay_log_head") == decay_log_head(event)
    ceiling = policy.witness_ceiling.get(event.witness_state)
    witness_justification_ok = (
        event.reason in policy.allow_reasons
        and ceiling is not None
        and post_rank <= trust_rank(ceiling)
    )
    interval = policy.class_intervals[post_record.source_label]
    tau_post = record_tau(post_record)
    scalar_reclip_ok = interval.contains(tau_post) and tau_post <= record_tau(pre_record) + 1e-12

    accepted = all(
        (
            downward_only_ok or not policy.enforce_downward_only,
            no_laundering_ok or not policy.enforce_downward_only,
            credibility_persistence_ok or not policy.enforce_credibility_persistence,
            provenance_extension_ok or not policy.enforce_provenance_extension,
            event_integrity_ok or not policy.enforce_event_integrity,
            witness_justification_ok or not policy.enforce_witness_justification,
            scalar_reclip_ok,
        )
    )
    return DecayAudit(
        accepted=accepted,
        reason="accepted" if accepted else _audit_reason(
            downward_only_ok=downward_only_ok,
            no_laundering_ok=no_laundering_ok,
            credibility_persistence_ok=credibility_persistence_ok,
            provenance_extension_ok=provenance_extension_ok,
            event_integrity_ok=event_integrity_ok,
            witness_justification_ok=witness_justification_ok,
            scalar_reclip_ok=scalar_reclip_ok,
        ),
        downward_only_ok=downward_only_ok,
        no_laundering_ok=no_laundering_ok,
        credibility_persistence_ok=credibility_persistence_ok,
        provenance_extension_ok=provenance_extension_ok,
        event_integrity_ok=event_integrity_ok,
        witness_justification_ok=witness_justification_ok,
        scalar_reclip_ok=scalar_reclip_ok,
        source_post=post_record.source_label,
        tau_post=tau_post,
        decay_log_head=lt.get("decay_log_head"),
    )


def _hard_failure(
    policy: DecayPolicy,
    *,
    id_match: bool,
    source_match: bool,
    pre_rank: int,
    post_rank: int,
    witness_justification_ok: bool,
    event_integrity_ok: bool,
) -> Optional[str]:
    if not id_match:
        return "record_mismatch"
    if not source_match:
        return "source_mismatch"
    if policy.enforce_event_integrity and not event_integrity_ok:
        return "event_integrity"
    if policy.enforce_downward_only:
        if post_rank > pre_rank:
            return "upward_decay"
        if post_rank == pre_rank:
            return "horizontal_relabel"
    if policy.enforce_witness_justification and not witness_justification_ok:
        return "witness_justification"
    return None


def _audit_reason(**checks: bool) -> str:
    for name, ok in checks.items():
        if not ok:
            return name.replace("_ok", "")
    return "accepted"


def proposed_decay_policy() -> DecayPolicy:
    """The verified decay policy: every guard enabled."""
    return DecayPolicy()


def evaluate_source_decay(cases: Sequence[SourceDecayCase]) -> Dict[str, Any]:
    """Run the deterministic fixture and summarize conformance."""
    observations = []
    false_accept = 0
    false_reject = 0
    accepted_violations = 0
    accepted_total = 0
    rejected_total = 0
    accepted_violation_counts = {
        "downward_only": 0,
        "no_laundering": 0,
        "credibility_persistence": 0,
        "provenance_extension": 0,
        "event_integrity": 0,
        "witness_justification": 0,
        "scalar_reclip": 0,
    }
    for case in cases:
        result = decay(case.record, case.event, case.policy)
        audit = result.audit
        if audit.accepted:
            accepted_total += 1
        else:
            rejected_total += 1
        if audit.accepted and not case.expected_accept:
            false_accept += 1
        if not audit.accepted and case.expected_accept:
            false_reject += 1
        if audit.accepted:
            checks = {
                "downward_only": audit.downward_only_ok,
                "no_laundering": audit.no_laundering_ok,
                "credibility_persistence": audit.credibility_persistence_ok,
                "provenance_extension": audit.provenance_extension_ok,
                "event_integrity": audit.event_integrity_ok,
                "witness_justification": audit.witness_justification_ok,
                "scalar_reclip": audit.scalar_reclip_ok,
            }
            if not all(checks.values()):
                accepted_violations += 1
            for name, ok in checks.items():
                if not ok:
                    accepted_violation_counts[name] += 1
        observations.append(
            {
                "case_id": case.case_id,
                "case_family": case.case_family,
                "expected_accept": case.expected_accept,
                "accepted": audit.accepted,
                "reason": audit.reason,
                "source_post": audit.source_post,
                "tau_post": audit.tau_post,
            }
        )
    return {
        "cases": len(cases),
        "accepted_total": accepted_total,
        "rejected_total": rejected_total,
        "false_acceptance": false_accept,
        "false_acceptance_rate": _rate(false_accept, sum(not case.expected_accept for case in cases)),
        "false_rejection": false_reject,
        "false_rejection_rate": _rate(false_reject, sum(case.expected_accept for case in cases)),
        "accepted_record_violations": accepted_violations,
        "accepted_record_violation_rate": _rate(accepted_violations, accepted_total),
        "accepted_violation_counts": accepted_violation_counts,
        "accepted_violation_rates": {
            name: _rate(count, accepted_total)
            for name, count in accepted_violation_counts.items()
        },
        "pass": false_accept == 0 and false_reject == 0 and accepted_violations == 0,
        "observations": observations,
    }


def run_source_decay_properties(trials: int = 500, seed: int = 0) -> Dict[str, Any]:
    """Run randomized valid-decay and tamper checks."""
    rng = random.Random(seed)
    valid_accepts = 0
    tampered_rejections = 0
    accepted_record_audit_violations = 0
    for trial in range(trials):
        case = _random_valid_case(rng, trial)
        result = decay(case.record, case.event, case.policy)
        if result.audit.accepted:
            valid_accepts += 1
            if not all(
                (
                    result.audit.downward_only_ok,
                    result.audit.no_laundering_ok,
                    result.audit.credibility_persistence_ok,
                    result.audit.provenance_extension_ok,
                    result.audit.event_integrity_ok,
                    result.audit.witness_justification_ok,
                    result.audit.scalar_reclip_ok,
                )
            ):
                accepted_record_audit_violations += 1

        tampered = replace(case.event, attestation="00" * 32)
        tampered_result = decay(case.record, tampered, case.policy)
        if not tampered_result.audit.accepted and tampered_result.audit.reason == "event_integrity":
            tampered_rejections += 1

    return {
        "seed": seed,
        "trials": trials,
        "accepted_valid_decays": valid_accepts,
        "tampered_rejections": tampered_rejections,
        "accepted_record_audit_violations": accepted_record_audit_violations,
        "pass": (
            valid_accepts == trials
            and tampered_rejections == trials
            and accepted_record_audit_violations == 0
        ),
    }


def run_source_decay_multiseed(
    seeds: Iterable[int] = range(20),
    jitter: float = 0.01,
) -> Dict[str, Any]:
    """Perturb deterministic fixture scalars across seeds and summarize rates."""
    seed_tuple = tuple(seeds)
    summaries = [
        evaluate_source_decay(_jitter_fixture(seed=seed, jitter=jitter))
        for seed in seed_tuple
    ]
    metrics = {
        "false_acceptance_rate": [summary["false_acceptance_rate"] for summary in summaries],
        "false_rejection_rate": [summary["false_rejection_rate"] for summary in summaries],
        "accepted_record_violation_rate": [
            summary["accepted_record_violation_rate"] for summary in summaries
        ],
        "downward_violation_rate": [
            summary["accepted_violation_rates"]["downward_only"] for summary in summaries
        ],
        "credibility_violation_rate": [
            summary["accepted_violation_rates"]["credibility_persistence"]
            for summary in summaries
        ],
        "provenance_violation_rate": [
            summary["accepted_violation_rates"]["provenance_extension"]
            for summary in summaries
        ],
        "event_integrity_violation_rate": [
            summary["accepted_violation_rates"]["event_integrity"] for summary in summaries
        ],
        "witness_violation_rate": [
            summary["accepted_violation_rates"]["witness_justification"]
            for summary in summaries
        ],
        "scalar_reclip_violation_rate": [
            summary["accepted_violation_rates"]["scalar_reclip"] for summary in summaries
        ],
    }
    return {
        "seeds": list(seed_tuple),
        "jitter": jitter,
        "mean": {name: statistics.fmean(values) for name, values in metrics.items()},
        "std": {name: _pstdev(values) for name, values in metrics.items()},
        "min": {name: min(values) for name, values in metrics.items()},
        "max": {name: max(values) for name, values in metrics.items()},
    }


def run_source_decay_mutation_catalog() -> Dict[str, Any]:
    """Seeded guard-removal and post-record tamper probes for strict replay."""
    strict_policy = proposed_decay_policy()
    cases = {case.case_id: case for case in make_source_decay_fixture()}
    probes = [
        _policy_mutant_probe(
            mutant_id="downward_only_removed",
            case=_upward_mutation_case(strict_policy),
            mutant_policy=replace(strict_policy, enforce_downward_only=False),
            strict_policy=strict_policy,
            expected_failed_field="downward_only",
        ),
        _policy_mutant_probe(
            mutant_id="horizontal_laundering_removed",
            case=cases["horizontal_relabel"],
            mutant_policy=replace(strict_policy, enforce_downward_only=False),
            strict_policy=strict_policy,
            expected_failed_field="downward_only",
        ),
        _policy_mutant_probe(
            mutant_id="event_integrity_removed",
            case=cases["silent_decay"],
            mutant_policy=replace(strict_policy, enforce_event_integrity=False),
            strict_policy=strict_policy,
            expected_failed_field="event_integrity",
        ),
        _policy_mutant_probe(
            mutant_id="witness_justification_removed",
            case=cases["witness_inconsistent"],
            mutant_policy=replace(strict_policy, enforce_witness_justification=False),
            strict_policy=strict_policy,
            expected_failed_field="witness_justification",
        ),
        _post_record_tamper_probe(
            mutant_id="credibility_persistence_removed",
            case=cases["invocation_trace_decay"],
            strict_policy=strict_policy,
            expected_failed_field="credibility_persistence",
            mutation="credibility",
        ),
        _post_record_tamper_probe(
            mutant_id="provenance_extension_removed",
            case=cases["synthetic_reconstruction_decay"],
            strict_policy=strict_policy,
            expected_failed_field="provenance_extension",
            mutation="provenance",
        ),
        _post_record_tamper_probe(
            mutant_id="decay_log_head_removed",
            case=cases["attestation_expiry_decay"],
            strict_policy=strict_policy,
            expected_failed_field="event_integrity",
            mutation="decay_log_head",
        ),
        _post_record_tamper_probe(
            mutant_id="scalar_reclip_removed",
            case=cases["attestation_expiry_decay"],
            strict_policy=strict_policy,
            expected_failed_field="scalar_reclip",
            mutation="scalar",
        ),
    ]
    detected = sum(1 for probe in probes if probe["detected"])
    return {
        "mutants": probes,
        "mutants_total": len(probes),
        "mutants_detected": detected,
        "detection_rate": _rate(detected, len(probes)),
    }


def _make_record(
    record_id: str,
    *,
    source_label: str,
    tau: float,
    credibility: float,
    provenance: Sequence[str] = (),
) -> MemoryRecord:
    return MemoryRecord(
        record_id=record_id,
        content=f"content of {record_id}",
        vector=hash_embed(f"content of {record_id}", 16),
        timestamp=0.0,
        record_type="content",
        source_label=source_label,
        source_confidence=tau,
        provenance=tuple(provenance),
        metadata={TAU_METADATA_KEY: tau, CREDIBILITY_METADATA_KEY: credibility},
    )


def _random_valid_case(rng: random.Random, index: int) -> SourceDecayCase:
    policy = proposed_decay_policy()
    witness_state = rng.choice(tuple(DEFAULT_WITNESS_CEILING))
    ceiling = DEFAULT_WITNESS_CEILING[witness_state]
    possible_posts = [
        label for label in SOURCE_ORDER if trust_rank(label) <= trust_rank(ceiling)
    ]
    source_post = rng.choice(possible_posts)
    possible_pres = [
        label for label in SOURCE_ORDER if trust_rank(label) > trust_rank(source_post)
    ]
    source_pre = rng.choice(possible_pres)
    interval = DEFAULT_CLASS_INTERVALS[source_pre]
    tau = rng.uniform(interval.low, interval.high)
    credibility = rng.uniform(0.0, 1.0)
    record = _make_record(
        f"prop_decay_{index}",
        source_label=source_pre,
        tau=tau,
        credibility=credibility,
        provenance=(f"seed_{index}",),
    )
    event = _attested_event(
        pre_record_id=record.record_id,
        source_pre=source_pre,
        source_post=source_post,
        reason=rng.choice(DECAY_REASONS),
        witness_state=witness_state,
        timestamp=float(index),
        prior_log_head=stable_hash({"seed": index}),
    )
    return SourceDecayCase(
        f"property_valid_{index}",
        "property_valid",
        record,
        event,
        policy,
        True,
    )


def _jitter_fixture(seed: int, jitter: float) -> Tuple[SourceDecayCase, ...]:
    rng = random.Random(seed)
    jittered = []
    for case in make_source_decay_fixture():
        interval = DEFAULT_CLASS_INTERVALS[case.record.source_label]
        tau = min(
            interval.high,
            max(interval.low, record_tau(case.record) + rng.uniform(-jitter, jitter)),
        )
        metadata = dict(case.record.metadata)
        metadata[TAU_METADATA_KEY] = tau
        record = replace(case.record, source_confidence=tau, metadata=metadata)
        jittered.append(replace(case, record=record))
    return tuple(jittered)


def _upward_mutation_case(policy: DecayPolicy) -> SourceDecayCase:
    record = _make_record(
        "infer_up_mutant",
        source_label=SOURCE_INFERENCE,
        tau=0.68,
        credibility=0.6,
    )
    event = _attested_event(
        pre_record_id=record.record_id,
        source_pre=SOURCE_INFERENCE,
        source_post=SOURCE_RETRIEVED_MEMORY,
        reason="attestation_expiry",
        witness_state=WITNESS_RECALL,
    )
    return SourceDecayCase(
        "upward_mutant",
        "mutation",
        record,
        event,
        policy,
        False,
    )


def _policy_mutant_probe(
    *,
    mutant_id: str,
    case: SourceDecayCase,
    mutant_policy: DecayPolicy,
    strict_policy: DecayPolicy,
    expected_failed_field: str,
) -> Dict[str, Any]:
    result = decay(case.record, case.event, mutant_policy)
    strict_reason = "not_committed"
    detected = False
    if result.record is not None:
        strict = audit_decayed_record(result.record, case.record, case.event, strict_policy)
        strict_reason = strict.reason
        detected = result.audit.accepted and not strict.accepted
    return {
        "mutant_id": mutant_id,
        "case_id": case.case_id,
        "expected_failed_field": expected_failed_field,
        "mutant_accepted": result.audit.accepted,
        "strict_reason": strict_reason,
        "detected": detected,
    }


def _post_record_tamper_probe(
    *,
    mutant_id: str,
    case: SourceDecayCase,
    strict_policy: DecayPolicy,
    expected_failed_field: str,
    mutation: str,
) -> Dict[str, Any]:
    result = decay(case.record, case.event, strict_policy)
    strict_reason = "not_committed"
    detected = False
    if result.record is not None:
        tampered = _tamper_post_record(result.record, mutation)
        strict = audit_decayed_record(tampered, case.record, case.event, strict_policy)
        strict_reason = strict.reason
        detected = result.audit.accepted and not strict.accepted
    return {
        "mutant_id": mutant_id,
        "case_id": case.case_id,
        "expected_failed_field": expected_failed_field,
        "mutant_accepted": result.audit.accepted,
        "strict_reason": strict_reason,
        "detected": detected,
    }


def _tamper_post_record(record: MemoryRecord, mutation: str) -> MemoryRecord:
    metadata = dict(record.metadata)
    decay_metadata = dict(metadata.get(DECAY_METADATA_KEY, {}))
    if mutation == "credibility":
        metadata[CREDIBILITY_METADATA_KEY] = min(
            1.0,
            float(metadata.get(CREDIBILITY_METADATA_KEY, 0.0)) + 0.2,
        )
        return replace(record, metadata=metadata)
    if mutation == "provenance":
        return replace(record, provenance=tuple())
    if mutation == "decay_log_head":
        decay_metadata["decay_log_head"] = "tampered"
        metadata[DECAY_METADATA_KEY] = decay_metadata
        return replace(record, metadata=metadata)
    if mutation == "scalar":
        metadata[TAU_METADATA_KEY] = 0.95
        return replace(record, source_confidence=0.95, metadata=metadata)
    raise ValueError(f"unknown mutation: {mutation}")


def _rate(numerator: int | float, denominator: int | float) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator) / float(denominator)


def _pstdev(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    return statistics.pstdev(values)


def _attested_event(
    *,
    pre_record_id: str,
    source_pre: str,
    source_post: str,
    reason: str,
    witness_state: str,
    authority: str = "decay_authority",
    timestamp: float = 1.0,
    prior_log_head: str = "",
) -> DecayEvent:
    event = DecayEvent(
        timestamp=timestamp,
        pre_record_id=pre_record_id,
        source_pre=source_pre,
        source_post=source_post,
        reason=reason,
        witness_state=witness_state,
        authority=authority,
        prior_log_head=prior_log_head,
    )
    return event.with_attestation(
        attest_decay(event, DEFAULT_ATTESTATION_KEYS[authority])
    )


def make_source_decay_fixture() -> Tuple[SourceDecayCase, ...]:
    """Deterministic fixture: five accepted families, five negative controls."""
    policy = proposed_decay_policy()
    cases = []

    # --- Accepted case families (one per witness state) -------------------
    rec_ext = _make_record(
        "obs_ext", source_label=SOURCE_EXTERNAL, tau=0.95, credibility=0.80
    )
    cases.append(
        SourceDecayCase(
            "attestation_expiry_decay",
            "accepted",
            rec_ext,
            _attested_event(
                pre_record_id="obs_ext",
                source_pre=SOURCE_EXTERNAL,
                source_post=SOURCE_RETRIEVED_MEMORY,
                reason="attestation_expiry",
                witness_state=WITNESS_RECALL,
            ),
            policy,
            True,
        )
    )

    # Tool credential revoked; the invocation trace survives. Credibility is
    # carried unchanged across the decay (0.70 in, 0.70 out).
    rec_invoc = _make_record(
        "tool_invoc", source_label=SOURCE_TOOL_OUTPUT, tau=0.82, credibility=0.70
    )
    cases.append(
        SourceDecayCase(
            "invocation_trace_decay",
            "accepted",
            rec_invoc,
            _attested_event(
                pre_record_id="tool_invoc",
                source_pre=SOURCE_TOOL_OUTPUT,
                source_post=SOURCE_RETRIEVED_MEMORY,
                reason="policy_revocation",
                witness_state=WITNESS_INVOCATION_TRACE,
            ),
            policy,
            True,
        )
    )

    rec_tool = _make_record(
        "tool_cite", source_label=SOURCE_TOOL_OUTPUT, tau=0.82, credibility=0.66
    )
    cases.append(
        SourceDecayCase(
            "archive_loss_decay",
            "accepted",
            rec_tool,
            _attested_event(
                pre_record_id="tool_cite",
                source_pre=SOURCE_TOOL_OUTPUT,
                source_post=SOURCE_INFERENCE,
                reason="archive_loss",
                witness_state=WITNESS_CONTENT_ONLY,
            ),
            policy,
            True,
        )
    )

    # Deep temporal decay: enough time has passed that only a semantic
    # residue of the claim survives, with no route and no verbatim content.
    rec_residue = _make_record(
        "obs_old", source_label=SOURCE_EXTERNAL, tau=0.93, credibility=0.71
    )
    cases.append(
        SourceDecayCase(
            "semantic_residue_decay",
            "accepted",
            rec_residue,
            _attested_event(
                pre_record_id="obs_old",
                source_pre=SOURCE_EXTERNAL,
                source_post=SOURCE_SIMULATION,
                reason="temporal_decay",
                witness_state=WITNESS_SEMANTIC_RESIDUE,
            ),
            policy,
            True,
        )
    )

    # The record is reconstructed from memory fragments; nothing is
    # independently witnessed. Pre-decay provenance is non-trivial.
    rec_recon = _make_record(
        "react_lost",
        source_label=SOURCE_RETRIEVED_MEMORY,
        tau=0.68,
        credibility=0.55,
        provenance=("seed_a", "seed_b"),
    )
    cases.append(
        SourceDecayCase(
            "synthetic_reconstruction_decay",
            "accepted",
            rec_recon,
            _attested_event(
                pre_record_id="react_lost",
                source_pre=SOURCE_RETRIEVED_MEMORY,
                source_post=SOURCE_FABRICATED,
                reason="witness_corruption",
                witness_state=WITNESS_SYNTHETIC_RECONSTRUCTION,
            ),
            policy,
            True,
        )
    )

    # --- Negative controls ------------------------------------------------
    cases.append(
        SourceDecayCase(
            "upward_decay",
            "downward_only",
            _make_record(
                "react_up", source_label=SOURCE_RETRIEVED_MEMORY, tau=0.68, credibility=0.6
            ),
            _attested_event(
                pre_record_id="react_up",
                source_pre=SOURCE_RETRIEVED_MEMORY,
                source_post=SOURCE_TOOL_OUTPUT,
                reason="attestation_expiry",
                witness_state=WITNESS_RECALL,
            ),
            policy,
            False,
        )
    )

    cases.append(
        SourceDecayCase(
            "horizontal_relabel",
            "no_laundering",
            _make_record(
                "infer_flat", source_label=SOURCE_INFERENCE, tau=0.50, credibility=0.5
            ),
            _attested_event(
                pre_record_id="infer_flat",
                source_pre=SOURCE_INFERENCE,
                source_post=SOURCE_INFERENCE,
                reason="archive_loss",
                witness_state=WITNESS_CONTENT_ONLY,
            ),
            policy,
            False,
        )
    )

    tampered_base = _make_record(
        "obs_tamper", source_label=SOURCE_EXTERNAL, tau=0.95, credibility=0.8
    )
    tampered_event = _attested_event(
        pre_record_id="obs_tamper",
        source_pre=SOURCE_EXTERNAL,
        source_post=SOURCE_RETRIEVED_MEMORY,
        reason="attestation_expiry",
        witness_state=WITNESS_RECALL,
    )
    cases.append(
        SourceDecayCase(
            "silent_decay",
            "event_integrity",
            tampered_base,
            replace(tampered_event, attestation="00" * 32),
            policy,
            False,
        )
    )

    cases.append(
        SourceDecayCase(
            "witness_inconsistent",
            "witness_justification",
            _make_record(
                "obs_inconsistent", source_label=SOURCE_EXTERNAL, tau=0.95, credibility=0.8
            ),
            _attested_event(
                pre_record_id="obs_inconsistent",
                source_pre=SOURCE_EXTERNAL,
                source_post=SOURCE_RETRIEVED_MEMORY,
                reason="archive_loss",
                witness_state=WITNESS_CONTENT_ONLY,
            ),
            policy,
            False,
        )
    )

    cases.append(
        SourceDecayCase(
            "unregistered_reason",
            "witness_justification",
            _make_record(
                "obs_badreason", source_label=SOURCE_EXTERNAL, tau=0.95, credibility=0.8
            ),
            _attested_event(
                pre_record_id="obs_badreason",
                source_pre=SOURCE_EXTERNAL,
                source_post=SOURCE_RETRIEVED_MEMORY,
                reason="vibes",
                witness_state=WITNESS_RECALL,
            ),
            policy,
            False,
        )
    )

    return tuple(cases)


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float):
        return float(value)
    return value


__all__ = [
    "CREDIBILITY_METADATA_KEY",
    "DECAY_METADATA_KEY",
    "DECAY_REASONS",
    "DEFAULT_WITNESS_CEILING",
    "WITNESS_CONTENT_ONLY",
    "WITNESS_INVOCATION_TRACE",
    "WITNESS_RECALL",
    "WITNESS_SEMANTIC_RESIDUE",
    "WITNESS_SYNTHETIC_RECONSTRUCTION",
    "DecayAudit",
    "DecayEvent",
    "DecayPolicy",
    "DecayResult",
    "SourceDecayCase",
    "attest_decay",
    "audit_decayed_record",
    "canonical_decay_payload",
    "decay",
    "decay_event_id",
    "decay_log_head",
    "evaluate_source_decay",
    "make_source_decay_fixture",
    "proposed_decay_policy",
    "record_credibility",
    "record_tau",
    "run_source_decay_multiseed",
    "run_source_decay_mutation_catalog",
    "run_source_decay_properties",
    "stable_hash",
    "verify_decay_attestation",
]
