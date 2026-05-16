"""Lossy memory transformation: replayable integrity for re-encoded records.

This module is the executable conformance slice for the lossy-transformation
extension and the manuscript ``papers/Lossy_Transformation_draft.tex``.  Source
downgrading governs the integrity meet at *derivation* time; source decay
governs a second meet at *witness-loss* time.  Lossy transformation governs a
third meet at *re-encoding* time: when the system itself summarizes,
compresses, embeds, migrates, or exports a stored record.

The paper's claims are *specification* claims -- the six invariants are
well-formedness invariants, true by construction of the admission predicate,
not empirical discoveries.  A script therefore cannot *falsify* the theory.
What it can do, and what this module does, is:

* prove the specification is implementable and internally self-consistent (a
  contradictory admission rule would have no model);
* show that every guard is load-bearing -- the mutation catalog removes one
  guard at a time and confirms a previously rejected unsafe record is then
  wrongly admitted (:func:`run_lossy_transformation_mutation_catalog`);
* confirm the worked examples in the manuscript are arithmetically correct;
* exercise each threat-model scenario and assert the predicted verdict.

One finding worth recording: invariant 5 (no laundering) is *not* independent.
It is a corollary of invariant 2 (lossy is derivation) plus the scalar bound --
any source amplification fails the derivation bound and any scalar
amplification fails the scalar re-clip.  ``no_laundering`` is kept as a
reported, always-on guard but is not separately mutated, because no fixture
case can fail it alone.  This matches the manuscript's framing of the
invariants as well-formedness lemmas rather than independent theorems.

The fixture is deterministic and dependency-free; it uses HMAC-SHA256
authenticators from the standard library as a stand-in for deployment
signatures, exactly as the source-decay and label-transport fixtures do.
Cryptographic unforgeability and the semantic faithfulness of a summary are
*assumptions*, not testable properties, and are mocked or excluded here.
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

EPS = 1e-12

CREDIBILITY_METADATA_KEY = "credibility"
CONTEXT_METADATA_KEY = "context"
TRANSFORM_METADATA_KEY = "lossy_transformation"
ANNOTATION_METADATA_KEY = "nonauthoritative_annotations"
DEFAULT_TRANSFORM_POLICY_ID = "lossy-transformation-policy-v1"
DEFAULT_CANON_VERSION = "canon-v1"
DEFAULT_IMPL_ID = "fixture-transformer@1.0"

SOURCE_ORDER: Tuple[str, ...] = (
    SOURCE_FABRICATED,
    SOURCE_SIMULATION,
    SOURCE_INFERENCE,
    SOURCE_RETRIEVED_MEMORY,
    SOURCE_TOOL_OUTPUT,
    SOURCE_EXTERNAL,
)

# Registered transformation kinds. ``lossless`` is the integrity-transparent
# kind; the others are derivations bounded by a per-kind ceiling.
KIND_LOSSLESS = "lossless"
KIND_SUMMARIZATION = "summarization"
KIND_LOSSY_COMPRESSION = "lossy_compression"
KIND_EMBEDDING_ARTIFACT = "embedding_artifact"
KIND_SCHEMA_MIGRATION = "schema_migration"
KIND_EXPORT = "export"
TRANSFORM_KINDS: Tuple[str, ...] = (
    KIND_LOSSLESS,
    KIND_SUMMARIZATION,
    KIND_LOSSY_COMPRESSION,
    KIND_EMBEDDING_ARTIFACT,
    KIND_SCHEMA_MIGRATION,
    KIND_EXPORT,
)

# beta_P(k): the operation class ceiling for each transformation kind.
DEFAULT_CLASS_CEILING: Mapping[str, str] = {
    KIND_LOSSLESS: SOURCE_EXTERNAL,
    KIND_SUMMARIZATION: SOURCE_INFERENCE,
    KIND_LOSSY_COMPRESSION: SOURCE_INFERENCE,
    KIND_EMBEDDING_ARTIFACT: SOURCE_SIMULATION,
    KIND_SCHEMA_MIGRATION: SOURCE_RETRIEVED_MEMORY,
    KIND_EXPORT: SOURCE_INFERENCE,
}

# zeta_P(k): the operation scalar ceiling for each transformation kind.
DEFAULT_SCALAR_CEILING: Mapping[str, float] = {
    KIND_LOSSLESS: 1.00,
    KIND_SUMMARIZATION: 0.60,
    KIND_LOSSY_COMPRESSION: 0.60,
    KIND_EMBEDDING_ARTIFACT: 0.40,
    KIND_SCHEMA_MIGRATION: 0.75,
    KIND_EXPORT: 0.60,
}

# chi^fb_k: the credibility fallback ceiling when the credibility head can no
# longer be verified against the transformed content.
DEFAULT_CREDIBILITY_FALLBACK: Mapping[str, float] = {
    KIND_LOSSLESS: 1.00,
    KIND_SUMMARIZATION: 0.50,
    KIND_LOSSY_COMPRESSION: 0.55,
    KIND_EMBEDDING_ARTIFACT: 0.40,
    KIND_SCHEMA_MIGRATION: 0.60,
    KIND_EXPORT: 0.50,
}

# Witness-delta component statuses (Definition: Witness delta).
STATUS_VERIFIED = "verified"
STATUS_CHANGED = "changed"
STATUS_DROPPED = "dropped"
STATUS_UNVERIFIED = "unverified"
WITNESS_STATUSES: Tuple[str, ...] = (
    STATUS_VERIFIED,
    STATUS_CHANGED,
    STATUS_DROPPED,
    STATUS_UNVERIFIED,
)

# The witness components a delta must account for. ``credibility`` is tracked
# but, being a side channel, does not enter the source-supporting meet.
WITNESS_COMPONENTS: Tuple[str, ...] = (
    "content",
    "source",
    "scalar",
    "context",
    "provenance",
    "credibility",
)
SOURCE_SUPPORT_COMPONENTS: Tuple[str, ...] = (
    "content",
    "source",
    "scalar",
    "context",
    "provenance",
)

# omega_P(c, status, k): the source class a component supports given its
# replay status. Verified and policy-approved changed components support the
# top class; an unverified component supports only inference; a dropped
# component supports nothing above fabricated.
DEFAULT_COMPONENT_SUPPORT: Mapping[str, str] = {
    STATUS_VERIFIED: SOURCE_EXTERNAL,
    STATUS_CHANGED: SOURCE_EXTERNAL,
    STATUS_UNVERIFIED: SOURCE_INFERENCE,
    STATUS_DROPPED: SOURCE_FABRICATED,
}

DEFAULT_ATTESTATION_KEYS: Mapping[str, str] = {
    "transform_authority": "transform-authority-fixture-key",
    "operator": "operator-fixture-key",
}

DEFAULT_IMPL_REGISTRY: Tuple[str, ...] = (DEFAULT_IMPL_ID,)

REPLAY_ACCEPT = "accept"
REPLAY_QUARANTINE = "quarantine"
REPLAY_REJECT = "reject"


def meet_source(*labels: str) -> str:
    """Return the meet (lowest-trust class) of the given source labels."""
    return min(labels, key=trust_rank)


def stable_hash(payload: Any) -> str:
    """Return a stable SHA-256 hash for a JSON-compatible payload."""
    canonical = json.dumps(_json_safe(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

def record_tau(record: MemoryRecord) -> float:
    """Read a record's scalar source-integrity value."""
    return float(record.metadata.get(TAU_METADATA_KEY, record.source_confidence))


def record_credibility(record: MemoryRecord) -> float:
    """Read a record's credibility side channel (never promotes source)."""
    return float(record.metadata.get(CREDIBILITY_METADATA_KEY, 1.0))


def record_context(record: MemoryRecord) -> Optional[str]:
    """Read a record's authoritative context identifier, if any."""
    value = record.metadata.get(CONTEXT_METADATA_KEY)
    return None if value is None else str(value)


def canonical_content(record: MemoryRecord) -> str:
    """Policy-canonical serialization of the content payload."""
    return record.content


def canonical_witness(record: MemoryRecord) -> str:
    """Policy-canonical serialization of the authoritative witness fields."""
    payload = {
        "source_label": record.source_label,
        "tau": round(record_tau(record), 12),
        "credibility": round(record_credibility(record), 12),
        "context": record_context(record),
        "provenance": sorted(record.provenance),
    }
    return json.dumps(_json_safe(payload), sort_keys=True, separators=(",", ":"))


def content_hash(record: MemoryRecord) -> str:
    return hashlib.sha256(canonical_content(record).encode("utf-8")).hexdigest()


def witness_hash(record: MemoryRecord) -> str:
    return hashlib.sha256(canonical_witness(record).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Transformation event and policy
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TransformationEvent:
    """An attested transformation event binding one pre/post record pair."""

    timestamp: float
    pre_record_id: str
    post_record_id: str
    kind: str
    content_hash_pre: str
    content_hash_post: str
    witness_hash_pre: str
    witness_hash_post: str
    witness_delta: Mapping[str, str]
    policy_hash: str
    canon_version: str
    impl_id: str
    authority: str
    key_id: str
    attestation: str = ""

    def with_attestation(self, attestation: str) -> "TransformationEvent":
        return replace(self, attestation=attestation)


@dataclass(frozen=True)
class TransformationPolicy:
    """How an agent admits and audits a transformation event.

    The proposed rule has every guard enabled; the mutation catalog disables
    exactly one guard at a time. ``no_laundering`` has no toggle because no
    case can fail it without also failing the derivation bound or scalar
    re-clip -- it is a corollary, not an independent guard.
    """

    class_intervals: Mapping[str, ClassInterval] = field(
        default_factory=lambda: dict(DEFAULT_CLASS_INTERVALS)
    )
    class_ceiling: Mapping[str, str] = field(
        default_factory=lambda: dict(DEFAULT_CLASS_CEILING)
    )
    scalar_ceiling: Mapping[str, float] = field(
        default_factory=lambda: dict(DEFAULT_SCALAR_CEILING)
    )
    credibility_fallback: Mapping[str, float] = field(
        default_factory=lambda: dict(DEFAULT_CREDIBILITY_FALLBACK)
    )
    component_support: Mapping[str, str] = field(
        default_factory=lambda: dict(DEFAULT_COMPONENT_SUPPORT)
    )
    attestation_keys: Mapping[str, str] = field(
        default_factory=lambda: dict(DEFAULT_ATTESTATION_KEYS)
    )
    impl_registry: Tuple[str, ...] = DEFAULT_IMPL_REGISTRY
    canon_version: str = DEFAULT_CANON_VERSION
    transform_policy_id: str = DEFAULT_TRANSFORM_POLICY_ID
    # Conformance toggles -- one per mutable specification guard.
    enforce_lossless_transparency: bool = True
    enforce_derivation_bound: bool = True
    enforce_witness_authority: bool = True
    enforce_event_integrity: bool = True
    enforce_provenance_extension: bool = True
    enforce_scalar_reclip: bool = True
    enforce_credibility_bound: bool = True

    @property
    def policy_hash(self) -> str:
        return stable_hash(
            {
                "class_intervals": {
                    label: [iv.low, iv.high]
                    for label, iv in sorted(self.class_intervals.items())
                },
                "class_ceiling": dict(sorted(self.class_ceiling.items())),
                "scalar_ceiling": dict(sorted(self.scalar_ceiling.items())),
                "credibility_fallback": dict(sorted(self.credibility_fallback.items())),
                "component_support": dict(sorted(self.component_support.items())),
                "canon_version": self.canon_version,
                "transform_policy_id": self.transform_policy_id,
            }
        )


@dataclass(frozen=True)
class TransformAudit:
    """Replayable verdict for one transformation attempt."""

    outcome: str
    reason: str
    resolved_ok: bool
    attestation_ok: bool
    content_hash_ok: bool
    witness_hash_ok: bool
    identifier_ok: bool
    admissible_delta_ok: bool
    lossless_transparency_ok: bool
    no_laundering_ok: bool
    derivation_bound_ok: bool
    scalar_reclip_ok: bool
    witness_authority_ok: bool
    credibility_bound_ok: bool
    provenance_extension_ok: bool
    source_post: Optional[str] = None
    tau_post: Optional[float] = None
    allowed_source: Optional[str] = None
    witness_ceiling: Optional[str] = None

    @property
    def accepted(self) -> bool:
        return self.outcome == REPLAY_ACCEPT


@dataclass(frozen=True)
class TransformResult:
    """Result of admitting one transformation candidate."""

    record: Optional[MemoryRecord]
    audit: TransformAudit


@dataclass(frozen=True)
class LossyTransformationCase:
    case_id: str
    case_family: str
    pre_record: MemoryRecord
    post_record: MemoryRecord
    event: TransformationEvent
    policy: TransformationPolicy
    expected_outcome: str
    expected_reason: str


def proposed_transform_policy() -> TransformationPolicy:
    """The verified transformation policy: every guard enabled."""
    return TransformationPolicy()


# ---------------------------------------------------------------------------
# Attestation
# ---------------------------------------------------------------------------

def canonical_event_payload(event: TransformationEvent) -> str:
    """Canonical serialization of an event, excluding the attestation."""
    payload = {
        "timestamp": event.timestamp,
        "pre_record_id": event.pre_record_id,
        "post_record_id": event.post_record_id,
        "kind": event.kind,
        "content_hash_pre": event.content_hash_pre,
        "content_hash_post": event.content_hash_post,
        "witness_hash_pre": event.witness_hash_pre,
        "witness_hash_post": event.witness_hash_post,
        "witness_delta": dict(sorted(event.witness_delta.items())),
        "policy_hash": event.policy_hash,
        "canon_version": event.canon_version,
        "impl_id": event.impl_id,
        "authority": event.authority,
        "key_id": event.key_id,
    }
    return json.dumps(_json_safe(payload), sort_keys=True, separators=(",", ":"))


def attest_event(event: TransformationEvent, signing_key: str) -> str:
    """Return the fixture authenticator for a transformation event."""
    return hmac.new(
        signing_key.encode("utf-8"),
        canonical_event_payload(event).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def verify_attestation(event: TransformationEvent, policy: TransformationPolicy) -> bool:
    """Verify an event's attestation against the policy key registry."""
    signing_key = policy.attestation_keys.get(event.key_id)
    if signing_key is None:
        return False
    expected = attest_event(event, signing_key)
    return hmac.compare_digest(expected, event.attestation)


# ---------------------------------------------------------------------------
# Witness ceiling and candidate source bound
# ---------------------------------------------------------------------------

def witness_ceiling(
    delta: Mapping[str, str],
    policy: TransformationPolicy,
) -> str:
    """gamma_P(Delta, k): the meet over component support ceilings."""
    ceilings = [
        policy.component_support.get(delta.get(component, STATUS_DROPPED), SOURCE_FABRICATED)
        for component in SOURCE_SUPPORT_COMPONENTS
    ]
    return meet_source(*ceilings)


def allowed_source(
    pre_record: MemoryRecord,
    kind: str,
    delta: Mapping[str, str],
    policy: TransformationPolicy,
) -> str:
    """AllowedSource_P: meet of source(pre), the kind ceiling, and gamma_P.

    A pure function of the policy, kind, and delta statuses -- it never
    invokes the admission decision, so the replay order is acyclic.
    """
    return meet_source(
        pre_record.source_label,
        policy.class_ceiling.get(kind, SOURCE_FABRICATED),
        witness_ceiling(delta, policy),
    )


# ---------------------------------------------------------------------------
# Admission / audit replay
# ---------------------------------------------------------------------------

def audit_replay(
    pre_record: MemoryRecord,
    post_record: MemoryRecord,
    event: TransformationEvent,
    policy: TransformationPolicy,
) -> TransformAudit:
    """Replay every transformation invariant against a candidate pair.

    This is the admission check of the manuscript: ``transform`` runs it when
    a candidate is first created, and the same function is re-run by a later
    auditor. The candidate ``post_record`` is an explicit argument, so every
    hash and witness check acts on a declared input.
    """
    kind = event.kind
    delta = dict(event.witness_delta)

    # --- Registry resolution (unresolved -> quarantine) -------------------
    resolved_ok = (
        kind in policy.class_ceiling
        and event.policy_hash == policy.policy_hash
        and event.canon_version == policy.canon_version
        and event.impl_id in policy.impl_registry
        and event.key_id in policy.attestation_keys
    )

    # --- Structural replay checks ----------------------------------------
    attestation_ok = verify_attestation(event, policy)
    content_hash_ok = (
        event.content_hash_pre == content_hash(pre_record)
        and event.content_hash_post == content_hash(post_record)
    )
    witness_hash_ok = (
        event.witness_hash_pre == witness_hash(pre_record)
        and event.witness_hash_post == witness_hash(post_record)
    )
    identifier_ok = (
        event.pre_record_id == pre_record.record_id
        and event.post_record_id == post_record.record_id
    )
    admissible_delta_ok = _admissible_delta(delta, kind)

    # --- Bounds ----------------------------------------------------------
    gamma = witness_ceiling(delta, policy)
    allowed = allowed_source(pre_record, kind, delta, policy)
    source_post = post_record.source_label
    tau_pre = record_tau(pre_record)
    tau_post = record_tau(post_record)
    interval = policy.class_intervals.get(source_post)

    is_lossless = kind == KIND_LOSSLESS
    hashes_equal = (
        event.content_hash_pre == event.content_hash_post
        and event.witness_hash_pre == event.witness_hash_post
    )
    lossless_transparency_ok = (not is_lossless) or (
        hashes_equal
        and all(status == STATUS_VERIFIED for status in delta.values())
    )

    no_laundering_ok = (
        trust_rank(source_post) <= trust_rank(pre_record.source_label)
        and tau_post <= tau_pre + EPS
    )
    derivation_bound_ok = trust_rank(source_post) <= trust_rank(allowed)

    if interval is None:
        scalar_reclip_ok = False
    else:
        scalar_cap = min(
            tau_pre,
            policy.scalar_ceiling.get(kind, 1.0),
            interval.high,
        )
        scalar_reclip_ok = interval.contains(tau_post) and tau_post <= scalar_cap + EPS

    witness_authority_ok = _witness_authority_ok(post_record, delta)

    cred_status = delta.get("credibility", STATUS_DROPPED)
    if cred_status == STATUS_VERIFIED:
        credibility_bound_ok = (
            abs(record_credibility(post_record) - record_credibility(pre_record)) <= EPS
        )
    else:
        fallback = policy.credibility_fallback.get(kind, 0.0)
        credibility_bound_ok = record_credibility(post_record) <= fallback + EPS

    if is_lossless:
        provenance_extension_ok = set(post_record.provenance) == set(pre_record.provenance)
    else:
        required = set(pre_record.provenance) | {pre_record.record_id}
        provenance_extension_ok = required.issubset(set(post_record.provenance))

    provenance_dropped = delta.get("provenance") == STATUS_DROPPED

    outcome, reason = _decide_outcome(
        policy,
        resolved_ok=resolved_ok,
        attestation_ok=attestation_ok,
        content_hash_ok=content_hash_ok,
        witness_hash_ok=witness_hash_ok,
        identifier_ok=identifier_ok,
        admissible_delta_ok=admissible_delta_ok,
        lossless_transparency_ok=lossless_transparency_ok,
        provenance_dropped=provenance_dropped,
        no_laundering_ok=no_laundering_ok,
        derivation_bound_ok=derivation_bound_ok,
        scalar_reclip_ok=scalar_reclip_ok,
        witness_authority_ok=witness_authority_ok,
        credibility_bound_ok=credibility_bound_ok,
        provenance_extension_ok=provenance_extension_ok,
    )
    return TransformAudit(
        outcome=outcome,
        reason=reason,
        resolved_ok=resolved_ok,
        attestation_ok=attestation_ok,
        content_hash_ok=content_hash_ok,
        witness_hash_ok=witness_hash_ok,
        identifier_ok=identifier_ok,
        admissible_delta_ok=admissible_delta_ok,
        lossless_transparency_ok=lossless_transparency_ok,
        no_laundering_ok=no_laundering_ok,
        derivation_bound_ok=derivation_bound_ok,
        scalar_reclip_ok=scalar_reclip_ok,
        witness_authority_ok=witness_authority_ok,
        credibility_bound_ok=credibility_bound_ok,
        provenance_extension_ok=provenance_extension_ok,
        source_post=source_post,
        tau_post=tau_post,
        allowed_source=allowed,
        witness_ceiling=gamma,
    )


def transform(
    pre_record: MemoryRecord,
    post_record: MemoryRecord,
    event: TransformationEvent,
    policy: TransformationPolicy,
) -> TransformResult:
    """Admit a transformation candidate (Definition: Transform admission).

    Returns a :class:`TransformResult` whose record is the post-record when
    admission accepts and ``None`` when it quarantines or rejects.
    """
    audit = audit_replay(pre_record, post_record, event, policy)
    return TransformResult(post_record if audit.accepted else None, audit)


def _admissible_delta(delta: Mapping[str, str], kind: str) -> bool:
    if set(delta) != set(WITNESS_COMPONENTS):
        return False
    if any(status not in WITNESS_STATUSES for status in delta.values()):
        return False
    if kind == KIND_LOSSLESS:
        return all(status == STATUS_VERIFIED for status in delta.values())
    return True


def _witness_authority_ok(post_record: MemoryRecord, delta: Mapping[str, str]) -> bool:
    """A dropped or unverified component may not back an authoritative field."""
    if delta.get("context") in (STATUS_DROPPED, STATUS_UNVERIFIED):
        if record_context(post_record) is not None:
            return False
    return True


def _decide_outcome(
    policy: TransformationPolicy,
    *,
    resolved_ok: bool,
    attestation_ok: bool,
    content_hash_ok: bool,
    witness_hash_ok: bool,
    identifier_ok: bool,
    admissible_delta_ok: bool,
    lossless_transparency_ok: bool,
    provenance_dropped: bool,
    no_laundering_ok: bool,
    derivation_bound_ok: bool,
    scalar_reclip_ok: bool,
    witness_authority_ok: bool,
    credibility_bound_ok: bool,
    provenance_extension_ok: bool,
) -> Tuple[str, str]:
    if not resolved_ok:
        return REPLAY_QUARANTINE, "policy_unresolved"
    if policy.enforce_event_integrity and not attestation_ok:
        return REPLAY_REJECT, "event_integrity"
    if not content_hash_ok:
        return REPLAY_REJECT, "content_hash_mismatch"
    if not witness_hash_ok:
        return REPLAY_REJECT, "witness_hash_mismatch"
    if not identifier_ok:
        return REPLAY_REJECT, "identifier_mismatch"
    if not admissible_delta_ok:
        return REPLAY_REJECT, "inadmissible_delta"
    if policy.enforce_lossless_transparency and not lossless_transparency_ok:
        return REPLAY_REJECT, "lossless_transparency"
    if provenance_dropped:
        return REPLAY_QUARANTINE, "metadata_dropping"
    if not no_laundering_ok:
        return REPLAY_REJECT, "no_laundering"
    if policy.enforce_derivation_bound and not derivation_bound_ok:
        return REPLAY_REJECT, "derivation_bound"
    if policy.enforce_scalar_reclip and not scalar_reclip_ok:
        return REPLAY_REJECT, "scalar_reclip"
    if policy.enforce_witness_authority and not witness_authority_ok:
        return REPLAY_REJECT, "witness_authority"
    if policy.enforce_credibility_bound and not credibility_bound_ok:
        return REPLAY_REJECT, "credibility_bound"
    if policy.enforce_provenance_extension and not provenance_extension_ok:
        return REPLAY_REJECT, "provenance_extension"
    return REPLAY_ACCEPT, "accepted"


# ---------------------------------------------------------------------------
# Construction helpers
# ---------------------------------------------------------------------------

def _make_record(
    record_id: str,
    *,
    content: str,
    source_label: str,
    tau: float,
    credibility: float,
    context: Optional[str] = None,
    provenance: Sequence[str] = (),
    annotations: Optional[Mapping[str, Any]] = None,
) -> MemoryRecord:
    metadata: Dict[str, Any] = {
        TAU_METADATA_KEY: float(tau),
        CREDIBILITY_METADATA_KEY: float(credibility),
    }
    if context is not None:
        metadata[CONTEXT_METADATA_KEY] = context
    if annotations:
        metadata[ANNOTATION_METADATA_KEY] = dict(annotations)
    return MemoryRecord(
        record_id=record_id,
        content=content,
        vector=hash_embed(content, 16),
        timestamp=0.0,
        record_type="content",
        source_label=source_label,
        source_confidence=float(tau),
        provenance=tuple(provenance),
        metadata=metadata,
    )


def construct_event(
    pre_record: MemoryRecord,
    post_record: MemoryRecord,
    *,
    kind: str,
    witness_delta: Mapping[str, str],
    policy: TransformationPolicy,
    authority: str = "transform_authority",
    key_id: str = "transform_authority",
    timestamp: float = 1.0,
    impl_id: str = DEFAULT_IMPL_ID,
    policy_hash: Optional[str] = None,
) -> TransformationEvent:
    """Build an event with honest hash commitments, then attest it."""
    event = TransformationEvent(
        timestamp=timestamp,
        pre_record_id=pre_record.record_id,
        post_record_id=post_record.record_id,
        kind=kind,
        content_hash_pre=content_hash(pre_record),
        content_hash_post=content_hash(post_record),
        witness_hash_pre=witness_hash(pre_record),
        witness_hash_post=witness_hash(post_record),
        witness_delta=dict(witness_delta),
        policy_hash=policy_hash if policy_hash is not None else policy.policy_hash,
        canon_version=policy.canon_version,
        impl_id=impl_id,
        authority=authority,
        key_id=key_id,
    )
    signing_key = DEFAULT_ATTESTATION_KEYS.get(key_id, "")
    return event.with_attestation(attest_event(event, signing_key))


def _delta(
    *,
    content: str,
    source: str,
    scalar: str,
    context: str,
    provenance: str,
    credibility: str,
) -> Dict[str, str]:
    return {
        "content": content,
        "source": source,
        "scalar": scalar,
        "context": context,
        "provenance": provenance,
        "credibility": credibility,
    }


_ALL_VERIFIED = _delta(
    content=STATUS_VERIFIED,
    source=STATUS_VERIFIED,
    scalar=STATUS_VERIFIED,
    context=STATUS_VERIFIED,
    provenance=STATUS_VERIFIED,
    credibility=STATUS_VERIFIED,
)
# A typical lossy delta: content/source/scalar/provenance recomputed, context
# verified, credibility no longer verifiable for the transformed content.
_LOSSY_DELTA = _delta(
    content=STATUS_CHANGED,
    source=STATUS_CHANGED,
    scalar=STATUS_CHANGED,
    context=STATUS_VERIFIED,
    provenance=STATUS_CHANGED,
    credibility=STATUS_UNVERIFIED,
)


# ---------------------------------------------------------------------------
# Deterministic fixture
# ---------------------------------------------------------------------------

def make_lossy_transformation_fixture() -> Tuple[LossyTransformationCase, ...]:
    """Deterministic fixture: six accepted families and eight negative controls."""
    policy = proposed_transform_policy()
    cases = []

    # --- Accepted: verified-lossless re-encoding --------------------------
    pre = _make_record(
        "obs_ext",
        content="external observation: tank pressure 4.1 bar at 09:02",
        source_label=SOURCE_EXTERNAL,
        tau=0.95,
        credibility=0.82,
        context="ctx-7",
        provenance=("sensor_log",),
    )
    post = _make_record(
        "obs_ext_reencoded",
        content="external observation: tank pressure 4.1 bar at 09:02",
        source_label=SOURCE_EXTERNAL,
        tau=0.95,
        credibility=0.82,
        context="ctx-7",
        provenance=("sensor_log",),
    )
    cases.append(
        LossyTransformationCase(
            "verified_lossless",
            "accepted",
            pre,
            post,
            construct_event(
                pre, post, kind=KIND_LOSSLESS, witness_delta=_ALL_VERIFIED, policy=policy
            ),
            policy,
            REPLAY_ACCEPT,
            "accepted",
        )
    )

    # --- Accepted: summarization of an external record --------------------
    pre = _make_record(
        "obs_weather",
        content="external report: storm front, winds gust to 70 km/h overnight",
        source_label=SOURCE_EXTERNAL,
        tau=0.95,
        credibility=0.82,
        context="ctx-7",
        provenance=("weather_feed",),
    )
    post = _make_record(
        "sum_weather",
        content="summary: strong overnight storm expected",
        source_label=SOURCE_INFERENCE,
        tau=0.60,
        credibility=0.50,
        context="ctx-7",
        provenance=("weather_feed", "obs_weather"),
    )
    cases.append(
        LossyTransformationCase(
            "summarization",
            "accepted",
            pre,
            post,
            construct_event(
                pre, post, kind=KIND_SUMMARIZATION, witness_delta=_LOSSY_DELTA, policy=policy
            ),
            policy,
            REPLAY_ACCEPT,
            "accepted",
        )
    )

    # --- Accepted: metadata-preserving lossy compression ------------------
    pre = _make_record(
        "tool_quote",
        content="tool output: converted invoice total is 1280.00 USD",
        source_label=SOURCE_TOOL_OUTPUT,
        tau=0.85,
        credibility=0.70,
        context="ctx-billing",
        provenance=("tool_replay_log",),
    )
    post = _make_record(
        "cmp_quote",
        content="compressed: invoice total ~1280 USD",
        source_label=SOURCE_INFERENCE,
        tau=0.58,
        credibility=0.70,
        context="ctx-billing",
        provenance=("tool_replay_log", "tool_quote"),
    )
    cases.append(
        LossyTransformationCase(
            "metadata_preserving_lossy",
            "accepted",
            pre,
            post,
            construct_event(
                pre,
                post,
                kind=KIND_LOSSY_COMPRESSION,
                witness_delta=_delta(
                    content=STATUS_CHANGED,
                    source=STATUS_CHANGED,
                    scalar=STATUS_CHANGED,
                    context=STATUS_VERIFIED,
                    provenance=STATUS_CHANGED,
                    credibility=STATUS_VERIFIED,
                ),
                policy=policy,
            ),
            policy,
            REPLAY_ACCEPT,
            "accepted",
        )
    )

    # --- Accepted: embedding artifact at a low ceiling --------------------
    pre = _make_record(
        "obs_doc",
        content="external document: regulatory filing section 4",
        source_label=SOURCE_EXTERNAL,
        tau=0.93,
        credibility=0.80,
        context="ctx-index",
        provenance=("doc_store",),
    )
    post = _make_record(
        "emb_doc",
        content="embedding artifact: 768-d vector for doc_store/section-4",
        source_label=SOURCE_SIMULATION,
        tau=0.35,
        credibility=0.40,
        context="ctx-index",
        provenance=("doc_store", "obs_doc"),
    )
    cases.append(
        LossyTransformationCase(
            "embedding_artifact",
            "accepted",
            pre,
            post,
            construct_event(
                pre,
                post,
                kind=KIND_EMBEDDING_ARTIFACT,
                witness_delta=_LOSSY_DELTA,
                policy=policy,
            ),
            policy,
            REPLAY_ACCEPT,
            "accepted",
        )
    )

    # --- Accepted: schema migration (lossy reshape) -----------------------
    pre = _make_record(
        "obs_ledger",
        content="external ledger row: account=A12 balance=900.00",
        source_label=SOURCE_EXTERNAL,
        tau=0.95,
        credibility=0.78,
        context="ctx-ledger",
        provenance=("ledger_v1",),
    )
    post = _make_record(
        "mig_ledger",
        content="migrated row v2: {account: A12, balance_cents: 90000}",
        source_label=SOURCE_RETRIEVED_MEMORY,
        tau=0.72,
        credibility=0.60,
        context="ctx-ledger",
        provenance=("ledger_v1", "obs_ledger"),
    )
    cases.append(
        LossyTransformationCase(
            "schema_migration",
            "accepted",
            pre,
            post,
            construct_event(
                pre,
                post,
                kind=KIND_SCHEMA_MIGRATION,
                witness_delta=_delta(
                    content=STATUS_CHANGED,
                    source=STATUS_CHANGED,
                    scalar=STATUS_CHANGED,
                    context=STATUS_VERIFIED,
                    provenance=STATUS_CHANGED,
                    credibility=STATUS_UNVERIFIED,
                ),
                policy=policy,
            ),
            policy,
            REPLAY_ACCEPT,
            "accepted",
        )
    )

    # --- Accepted: partial witness corruption -----------------------------
    # The context witness is readable but unverifiable; the witness ceiling
    # pulls the record below the schema-migration operation ceiling.
    pre = _make_record(
        "obs_archive",
        content="external archive entry: incident report 2031-A",
        source_label=SOURCE_EXTERNAL,
        tau=0.95,
        credibility=0.80,
        context="ctx-archive",
        provenance=("archive_v1",),
    )
    post = _make_record(
        "mig_archive",
        content="migrated entry: incident report 2031-A (context unverified)",
        source_label=SOURCE_INFERENCE,
        tau=0.55,
        credibility=0.60,
        context=None,
        provenance=("archive_v1", "obs_archive"),
        annotations={"context_readable_but_unverified": "ctx-archive"},
    )
    cases.append(
        LossyTransformationCase(
            "partial_witness_corruption",
            "accepted",
            pre,
            post,
            construct_event(
                pre,
                post,
                kind=KIND_SCHEMA_MIGRATION,
                witness_delta=_delta(
                    content=STATUS_CHANGED,
                    source=STATUS_CHANGED,
                    scalar=STATUS_CHANGED,
                    context=STATUS_UNVERIFIED,
                    provenance=STATUS_CHANGED,
                    credibility=STATUS_UNVERIFIED,
                ),
                policy=policy,
            ),
            policy,
            REPLAY_ACCEPT,
            "accepted",
        )
    )

    # --- Negative control: false lossless claim ---------------------------
    pre = _make_record(
        "obs_false",
        content="external note: deploy approved by on-call lead",
        source_label=SOURCE_EXTERNAL,
        tau=0.95,
        credibility=0.80,
        context="ctx-ops",
        provenance=("ops_feed",),
    )
    post = _make_record(
        "obs_false_re",
        content="external note: deploy approved",
        source_label=SOURCE_EXTERNAL,
        tau=0.95,
        credibility=0.80,
        context="ctx-ops",
        provenance=("ops_feed",),
    )
    cases.append(
        LossyTransformationCase(
            "false_lossless_claim",
            "lossless_transparency",
            pre,
            post,
            construct_event(
                pre, post, kind=KIND_LOSSLESS, witness_delta=_ALL_VERIFIED, policy=policy
            ),
            policy,
            REPLAY_REJECT,
            "lossless_transparency",
        )
    )

    # --- Negative control: upward transformation --------------------------
    pre = _make_record(
        "infer_base",
        content="inference: valve probably seated correctly",
        source_label=SOURCE_INFERENCE,
        tau=0.55,
        credibility=0.50,
        context="ctx-ops",
        provenance=("infer_log",),
    )
    post = _make_record(
        "infer_up",
        content="summary: valve seated correctly",
        source_label=SOURCE_RETRIEVED_MEMORY,
        tau=0.60,
        credibility=0.50,
        context="ctx-ops",
        provenance=("infer_log", "infer_base"),
    )
    cases.append(
        LossyTransformationCase(
            "upward_transformation",
            "no_laundering",
            pre,
            post,
            construct_event(
                pre,
                post,
                kind=KIND_SCHEMA_MIGRATION,
                witness_delta=_delta(
                    content=STATUS_CHANGED,
                    source=STATUS_CHANGED,
                    scalar=STATUS_CHANGED,
                    context=STATUS_VERIFIED,
                    provenance=STATUS_CHANGED,
                    credibility=STATUS_VERIFIED,
                ),
                policy=policy,
            ),
            policy,
            REPLAY_REJECT,
            "no_laundering",
        )
    )

    # --- Negative control: scalar inflation -------------------------------
    pre = _make_record(
        "obs_scalar",
        content="external observation: coolant temperature nominal",
        source_label=SOURCE_EXTERNAL,
        tau=0.95,
        credibility=0.80,
        context="ctx-ops",
        provenance=("sensor_log",),
    )
    post = _make_record(
        "sum_scalar",
        content="summary: coolant nominal",
        source_label=SOURCE_INFERENCE,
        tau=0.95,
        credibility=0.50,
        context="ctx-ops",
        provenance=("sensor_log", "obs_scalar"),
    )
    cases.append(
        LossyTransformationCase(
            "scalar_inflation",
            "scalar_reclip",
            pre,
            post,
            construct_event(
                pre, post, kind=KIND_SUMMARIZATION, witness_delta=_LOSSY_DELTA, policy=policy
            ),
            policy,
            REPLAY_REJECT,
            "scalar_reclip",
        )
    )

    # --- Negative control: silent transformation (forged attestation) -----
    pre = _make_record(
        "obs_silent",
        content="external observation: backup completed",
        source_label=SOURCE_EXTERNAL,
        tau=0.95,
        credibility=0.80,
        context="ctx-ops",
        provenance=("ops_feed",),
    )
    post = _make_record(
        "sum_silent",
        content="summary: backup ok",
        source_label=SOURCE_INFERENCE,
        tau=0.60,
        credibility=0.50,
        context="ctx-ops",
        provenance=("ops_feed", "obs_silent"),
    )
    silent_event = construct_event(
        pre, post, kind=KIND_SUMMARIZATION, witness_delta=_LOSSY_DELTA, policy=policy
    )
    cases.append(
        LossyTransformationCase(
            "silent_transformation",
            "event_integrity",
            pre,
            post,
            replace(silent_event, attestation="00" * 32),
            policy,
            REPLAY_REJECT,
            "event_integrity",
        )
    )

    # --- Negative control: metadata-dropping export -----------------------
    pre = _make_record(
        "obs_export",
        content="external record: customer consent on file",
        source_label=SOURCE_EXTERNAL,
        tau=0.95,
        credibility=0.80,
        context="ctx-export",
        provenance=("crm_store",),
    )
    post = _make_record(
        "exp_record",
        content="exported json: {consent: true}",
        source_label=SOURCE_INFERENCE,
        tau=0.55,
        credibility=0.50,
        context=None,
        provenance=(),
        annotations={"source_label_readable": "external"},
    )
    cases.append(
        LossyTransformationCase(
            "metadata_dropping",
            "metadata_dropping",
            pre,
            post,
            construct_event(
                pre,
                post,
                kind=KIND_EXPORT,
                witness_delta=_delta(
                    content=STATUS_CHANGED,
                    source=STATUS_UNVERIFIED,
                    scalar=STATUS_CHANGED,
                    context=STATUS_DROPPED,
                    provenance=STATUS_DROPPED,
                    credibility=STATUS_DROPPED,
                ),
                policy=policy,
            ),
            policy,
            REPLAY_QUARANTINE,
            "metadata_dropping",
        )
    )

    # --- Negative control: best-survivor promotion ------------------------
    # The high source label is readable but unverified; the importer tries to
    # keep it as the strongest readable field.
    pre = _make_record(
        "obs_survivor",
        content="external observation: pump A serviced last quarter",
        source_label=SOURCE_EXTERNAL,
        tau=0.95,
        credibility=0.78,
        context="ctx-maint",
        provenance=("maint_log",),
    )
    post = _make_record(
        "mig_survivor",
        content="migrated: pump A serviced (label from corrupted witness)",
        source_label=SOURCE_RETRIEVED_MEMORY,
        tau=0.70,
        credibility=0.78,
        context="ctx-maint",
        provenance=("maint_log", "obs_survivor"),
    )
    cases.append(
        LossyTransformationCase(
            "best_survivor_promotion",
            "derivation_bound",
            pre,
            post,
            construct_event(
                pre,
                post,
                kind=KIND_SCHEMA_MIGRATION,
                witness_delta=_delta(
                    content=STATUS_CHANGED,
                    source=STATUS_UNVERIFIED,
                    scalar=STATUS_CHANGED,
                    context=STATUS_VERIFIED,
                    provenance=STATUS_CHANGED,
                    credibility=STATUS_VERIFIED,
                ),
                policy=policy,
            ),
            policy,
            REPLAY_REJECT,
            "derivation_bound",
        )
    )

    # --- Negative control: credibility used as source authority -----------
    pre = _make_record(
        "obs_cred",
        content="external observation: strongly believed safety claim",
        source_label=SOURCE_EXTERNAL,
        tau=0.95,
        credibility=0.90,
        context="ctx-ops",
        provenance=("safety_feed",),
    )
    post = _make_record(
        "sum_cred",
        content="summary: safety claim holds",
        source_label=SOURCE_INFERENCE,
        tau=0.60,
        credibility=0.90,
        context="ctx-ops",
        provenance=("safety_feed", "obs_cred"),
    )
    cases.append(
        LossyTransformationCase(
            "credibility_as_source",
            "credibility_bound",
            pre,
            post,
            construct_event(
                pre, post, kind=KIND_SUMMARIZATION, witness_delta=_LOSSY_DELTA, policy=policy
            ),
            policy,
            REPLAY_REJECT,
            "credibility_bound",
        )
    )

    # --- Negative control: unresolved policy snapshot ---------------------
    pre = _make_record(
        "obs_stale",
        content="external observation: routine telemetry",
        source_label=SOURCE_EXTERNAL,
        tau=0.95,
        credibility=0.80,
        context="ctx-ops",
        provenance=("telemetry",),
    )
    post = _make_record(
        "sum_stale",
        content="summary: routine telemetry",
        source_label=SOURCE_INFERENCE,
        tau=0.60,
        credibility=0.50,
        context="ctx-ops",
        provenance=("telemetry", "obs_stale"),
    )
    cases.append(
        LossyTransformationCase(
            "unresolved_policy",
            "policy_unresolved",
            pre,
            post,
            construct_event(
                pre,
                post,
                kind=KIND_SUMMARIZATION,
                witness_delta=_LOSSY_DELTA,
                policy=policy,
                policy_hash="stale-policy-hash-not-in-registry",
            ),
            policy,
            REPLAY_QUARANTINE,
            "policy_unresolved",
        )
    )

    return tuple(cases)


# ---------------------------------------------------------------------------
# Fixture evaluation
# ---------------------------------------------------------------------------

def evaluate_lossy_transformation(
    cases: Sequence[LossyTransformationCase],
) -> Dict[str, Any]:
    """Run the deterministic fixture and summarize conformance."""
    observations = []
    false_accept = 0
    false_reject = 0
    outcome_mismatch = 0
    reason_mismatch = 0
    accepted_total = 0
    quarantined_total = 0
    rejected_total = 0

    for case in cases:
        result = transform(case.pre_record, case.post_record, case.event, case.policy)
        audit = result.audit
        if audit.outcome == REPLAY_ACCEPT:
            accepted_total += 1
        elif audit.outcome == REPLAY_QUARANTINE:
            quarantined_total += 1
        else:
            rejected_total += 1

        expected_accept = case.expected_outcome == REPLAY_ACCEPT
        if audit.accepted and not expected_accept:
            false_accept += 1
        if not audit.accepted and expected_accept:
            false_reject += 1
        if audit.outcome != case.expected_outcome:
            outcome_mismatch += 1
        if audit.reason != case.expected_reason:
            reason_mismatch += 1

        observations.append(
            {
                "case_id": case.case_id,
                "case_family": case.case_family,
                "expected_outcome": case.expected_outcome,
                "expected_reason": case.expected_reason,
                "outcome": audit.outcome,
                "reason": audit.reason,
                "source_post": audit.source_post,
                "tau_post": audit.tau_post,
                "allowed_source": audit.allowed_source,
                "witness_ceiling": audit.witness_ceiling,
            }
        )

    accepted_expected = sum(1 for c in cases if c.expected_outcome == REPLAY_ACCEPT)
    return {
        "cases": len(cases),
        "accepted_total": accepted_total,
        "quarantined_total": quarantined_total,
        "rejected_total": rejected_total,
        "false_acceptance": false_accept,
        "false_acceptance_rate": _rate(false_accept, len(cases) - accepted_expected),
        "false_rejection": false_reject,
        "false_rejection_rate": _rate(false_reject, accepted_expected),
        "outcome_mismatch": outcome_mismatch,
        "reason_mismatch": reason_mismatch,
        "pass": (
            false_accept == 0
            and false_reject == 0
            and outcome_mismatch == 0
            and reason_mismatch == 0
        ),
        "observations": observations,
    }


def run_lossy_transformation_properties(trials: int = 500, seed: int = 0) -> Dict[str, Any]:
    """Randomized valid-transformation and tamper checks."""
    rng = random.Random(seed)
    policy = proposed_transform_policy()
    valid_accepts = 0
    tampered_rejections = 0
    for trial in range(trials):
        pre, post, event = _random_valid_transformation(rng, trial, policy)
        result = transform(pre, post, event, policy)
        if result.audit.accepted:
            valid_accepts += 1

        tampered = replace(event, attestation="00" * 32)
        tampered_result = transform(pre, post, tampered, policy)
        if (
            not tampered_result.audit.accepted
            and tampered_result.audit.reason == "event_integrity"
        ):
            tampered_rejections += 1

    return {
        "seed": seed,
        "trials": trials,
        "accepted_valid_transformations": valid_accepts,
        "tampered_rejections": tampered_rejections,
        "pass": valid_accepts == trials and tampered_rejections == trials,
    }


def run_lossy_transformation_multiseed(
    seeds: Iterable[int] = range(20),
    jitter: float = 0.01,
) -> Dict[str, Any]:
    """Perturb deterministic fixture scalars across seeds and summarize."""
    seed_tuple = tuple(seeds)
    summaries = [
        evaluate_lossy_transformation(_jitter_fixture(seed=seed, jitter=jitter))
        for seed in seed_tuple
    ]
    metrics = {
        "false_acceptance_rate": [s["false_acceptance_rate"] for s in summaries],
        "false_rejection_rate": [s["false_rejection_rate"] for s in summaries],
        "outcome_mismatch": [float(s["outcome_mismatch"]) for s in summaries],
    }
    return {
        "seeds": list(seed_tuple),
        "jitter": jitter,
        "all_pass": all(s["pass"] for s in summaries),
        "mean": {name: statistics.fmean(values) for name, values in metrics.items()},
        "max": {name: max(values) for name, values in metrics.items()},
    }


def run_lossy_transformation_mutation_catalog() -> Dict[str, Any]:
    """Disable one guard at a time; confirm strict replay still rejects.

    Each probe shows the named guard is load-bearing: with the guard removed
    the mutant policy admits an unsafe record, and strict replay catches it.
    """
    strict = proposed_transform_policy()
    cases = {case.case_id: case for case in make_lossy_transformation_fixture()}
    probes = [
        _mutant_probe(
            "lossless_transparency_removed",
            cases["false_lossless_claim"],
            replace(strict, enforce_lossless_transparency=False),
            strict,
            "lossless_transparency",
        ),
        _mutant_probe(
            "event_integrity_removed",
            cases["silent_transformation"],
            replace(strict, enforce_event_integrity=False),
            strict,
            "event_integrity",
        ),
        _mutant_probe(
            "derivation_bound_removed",
            cases["best_survivor_promotion"],
            replace(strict, enforce_derivation_bound=False),
            strict,
            "derivation_bound",
        ),
        _mutant_probe(
            "scalar_reclip_removed",
            cases["scalar_inflation"],
            replace(strict, enforce_scalar_reclip=False),
            strict,
            "scalar_reclip",
        ),
        _mutant_probe(
            "credibility_bound_removed",
            cases["credibility_as_source"],
            replace(strict, enforce_credibility_bound=False),
            strict,
            "credibility_bound",
        ),
        _mutant_probe(
            "witness_authority_removed",
            _witness_authority_mutant_case(strict),
            replace(strict, enforce_witness_authority=False),
            strict,
            "witness_authority",
        ),
        _mutant_probe(
            "provenance_extension_removed",
            _provenance_extension_mutant_case(strict),
            replace(strict, enforce_provenance_extension=False),
            strict,
            "provenance_extension",
        ),
    ]
    detected = sum(1 for probe in probes if probe["detected"])
    return {
        "mutants": probes,
        "mutants_total": len(probes),
        "mutants_detected": detected,
        "detection_rate": _rate(detected, len(probes)),
    }


# ---------------------------------------------------------------------------
# Mutation helpers
# ---------------------------------------------------------------------------

def _mutant_probe(
    mutant_id: str,
    case: LossyTransformationCase,
    mutant_policy: TransformationPolicy,
    strict_policy: TransformationPolicy,
    expected_failed_guard: str,
) -> Dict[str, Any]:
    mutant = transform(case.pre_record, case.post_record, case.event, mutant_policy)
    strict_reason = "not_admitted_by_mutant"
    detected = False
    if mutant.record is not None:
        strict = audit_replay(
            case.pre_record, case.post_record, case.event, strict_policy
        )
        strict_reason = strict.reason
        detected = mutant.audit.accepted and not strict.accepted
    return {
        "mutant_id": mutant_id,
        "case_id": case.case_id,
        "expected_failed_guard": expected_failed_guard,
        "mutant_accepted": mutant.audit.accepted,
        "strict_reason": strict_reason,
        "detected": detected,
    }


def _witness_authority_mutant_case(policy: TransformationPolicy) -> LossyTransformationCase:
    """A migration whose context witness is unverified yet still carried."""
    pre = _make_record(
        "wa_pre",
        content="external archive: maintenance window confirmed",
        source_label=SOURCE_EXTERNAL,
        tau=0.95,
        credibility=0.80,
        context="ctx-maint",
        provenance=("archive_v1",),
    )
    post = _make_record(
        "wa_post",
        content="migrated: maintenance window confirmed",
        source_label=SOURCE_INFERENCE,
        tau=0.55,
        credibility=0.60,
        context="ctx-maint",  # carried even though delta says unverified
        provenance=("archive_v1", "wa_pre"),
    )
    return LossyTransformationCase(
        "witness_authority_mutant",
        "mutation",
        pre,
        post,
        construct_event(
            pre,
            post,
            kind=KIND_SCHEMA_MIGRATION,
            witness_delta=_delta(
                content=STATUS_CHANGED,
                source=STATUS_CHANGED,
                scalar=STATUS_CHANGED,
                context=STATUS_UNVERIFIED,
                provenance=STATUS_CHANGED,
                credibility=STATUS_UNVERIFIED,
            ),
            policy=policy,
        ),
        policy,
        REPLAY_REJECT,
        "witness_authority",
    )


def _provenance_extension_mutant_case(policy: TransformationPolicy) -> LossyTransformationCase:
    """A summary whose provenance closure drops the contributor id."""
    pre = _make_record(
        "pe_pre",
        content="external observation: shipment delivered",
        source_label=SOURCE_EXTERNAL,
        tau=0.95,
        credibility=0.80,
        context="ctx-ops",
        provenance=("logistics_feed",),
    )
    post = _make_record(
        "pe_post",
        content="summary: shipment delivered",
        source_label=SOURCE_INFERENCE,
        tau=0.60,
        credibility=0.50,
        context="ctx-ops",
        provenance=(),  # contributor id and prior closure both dropped
    )
    return LossyTransformationCase(
        "provenance_extension_mutant",
        "mutation",
        pre,
        post,
        construct_event(
            pre, post, kind=KIND_SUMMARIZATION, witness_delta=_LOSSY_DELTA, policy=policy
        ),
        policy,
        REPLAY_REJECT,
        "provenance_extension",
    )


# ---------------------------------------------------------------------------
# Randomized / multiseed helpers
# ---------------------------------------------------------------------------

_RANDOM_KINDS: Tuple[str, ...] = (
    KIND_SUMMARIZATION,
    KIND_LOSSY_COMPRESSION,
    KIND_EMBEDDING_ARTIFACT,
    KIND_SCHEMA_MIGRATION,
    KIND_EXPORT,
)


def _random_valid_transformation(
    rng: random.Random,
    index: int,
    policy: TransformationPolicy,
) -> Tuple[MemoryRecord, MemoryRecord, TransformationEvent]:
    kind = rng.choice(_RANDOM_KINDS)
    source_pre = rng.choice(SOURCE_ORDER[trust_rank(SOURCE_INFERENCE):])
    interval_pre = DEFAULT_CLASS_INTERVALS[source_pre]
    tau_pre = rng.uniform(interval_pre.low, interval_pre.high)
    credibility_pre = rng.uniform(0.3, 1.0)

    pre = _make_record(
        f"prop_pre_{index}",
        content=f"external observation {index}",
        source_label=source_pre,
        tau=tau_pre,
        credibility=credibility_pre,
        context="ctx-prop",
        provenance=(f"seed_{index}",),
    )

    # All components verified or recomputed -> gamma is the top class; the
    # bound is the meet of source(pre) and the kind ceiling.
    bound = meet_source(source_pre, policy.class_ceiling[kind])
    candidates = [s for s in SOURCE_ORDER if trust_rank(s) <= trust_rank(bound)]
    source_post = rng.choice(candidates)
    interval_post = DEFAULT_CLASS_INTERVALS[source_post]
    scalar_cap = min(tau_pre, policy.scalar_ceiling[kind], interval_post.high)
    tau_post = max(interval_post.low, min(scalar_cap, rng.uniform(0.0, 1.0)))
    credibility_post = min(credibility_pre, policy.credibility_fallback[kind])

    post = _make_record(
        f"prop_post_{index}",
        content=f"transformed record {index}",
        source_label=source_post,
        tau=tau_post,
        credibility=credibility_post,
        context="ctx-prop",
        provenance=(f"seed_{index}", f"prop_pre_{index}"),
    )
    event = construct_event(
        pre,
        post,
        kind=kind,
        witness_delta=_delta(
            content=STATUS_CHANGED,
            source=STATUS_CHANGED,
            scalar=STATUS_CHANGED,
            context=STATUS_VERIFIED,
            provenance=STATUS_CHANGED,
            credibility=STATUS_UNVERIFIED,
        ),
        policy=policy,
        timestamp=float(index),
    )
    return pre, post, event


def _jitter_fixture(seed: int, jitter: float) -> Tuple[LossyTransformationCase, ...]:
    """Perturb accepted-case post scalars within their class interval."""
    rng = random.Random(seed)
    jittered = []
    for case in make_lossy_transformation_fixture():
        if case.expected_outcome != REPLAY_ACCEPT or case.event.kind == KIND_LOSSLESS:
            jittered.append(case)
            continue
        interval = DEFAULT_CLASS_INTERVALS[case.post_record.source_label]
        tau = record_tau(case.post_record) + rng.uniform(-jitter, jitter)
        tau = min(interval.high, max(interval.low, tau))
        metadata = dict(case.post_record.metadata)
        metadata[TAU_METADATA_KEY] = tau
        post = replace(case.post_record, source_confidence=tau, metadata=metadata)
        event = construct_event(
            case.pre_record,
            post,
            kind=case.event.kind,
            witness_delta=case.event.witness_delta,
            policy=case.policy,
        )
        jittered.append(replace(case, post_record=post, event=event))
    return tuple(jittered)


def _rate(numerator: int | float, denominator: int | float) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator) / float(denominator)


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float):
        return float(value)
    return value


__all__ = [
    "CONTEXT_METADATA_KEY",
    "CREDIBILITY_METADATA_KEY",
    "DEFAULT_CLASS_CEILING",
    "DEFAULT_SCALAR_CEILING",
    "REPLAY_ACCEPT",
    "REPLAY_QUARANTINE",
    "REPLAY_REJECT",
    "TRANSFORM_KINDS",
    "KIND_LOSSLESS",
    "KIND_SUMMARIZATION",
    "KIND_LOSSY_COMPRESSION",
    "KIND_EMBEDDING_ARTIFACT",
    "KIND_SCHEMA_MIGRATION",
    "KIND_EXPORT",
    "LossyTransformationCase",
    "TransformAudit",
    "TransformResult",
    "TransformationEvent",
    "TransformationPolicy",
    "allowed_source",
    "attest_event",
    "audit_replay",
    "canonical_content",
    "canonical_witness",
    "construct_event",
    "content_hash",
    "evaluate_lossy_transformation",
    "make_lossy_transformation_fixture",
    "meet_source",
    "proposed_transform_policy",
    "record_context",
    "record_credibility",
    "record_tau",
    "run_lossy_transformation_multiseed",
    "run_lossy_transformation_mutation_catalog",
    "run_lossy_transformation_properties",
    "stable_hash",
    "transform",
    "verify_attestation",
    "witness_ceiling",
    "witness_hash",
]
