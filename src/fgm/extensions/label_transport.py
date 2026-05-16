"""Label transport and cross-agent provenance (paper Future Work 4).

This module is the executable conformance slice for the label-transport
extension.  It deliberately keeps deployment concerns small and deterministic:
the fixture uses HMAC-SHA256 authenticators from the Python standard library
instead of pulling in a public-key dependency.  The security property tested
here is the one needed by the paper's invariant: the record content, source
label, scalar valuation, provenance witness, policy hashes, and issuer identity
are bound to one canonical payload, and verified import cannot promote them.

The implementation distinguishes three paths:

* hard verification failures produce no verified import;
* missing auxiliary attestations may continue only through explicit fallback
  annotations; and
* successful imports re-inscribe a local ``MemoryRecord`` whose label and
  scalar value are capped by translation, issuer ceilings, and local interval
  consistency.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import statistics
import unicodedata
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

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


DEFAULT_TAXONOMY_ID = "source-downgrading-core-v1"
DEFAULT_POLICY_HASH = "source-downgrading-import-policy-v1"
DEFAULT_IMPORT_CONTEXT_ID = "audit_import"
DEFAULT_IMPORT_CONTEXT_POLICY_HASH = "source-downgrading-import-context-v1"
DEFAULT_CREDIBILITY_FALLBACK = 0.50
LABEL_TRANSPORT_METADATA_KEY = "label_transport"


class ImportStatus:
    """Typed outcome of a verified-import attempt.

    ``REJECTED`` and ``SOURCE_UNCERTAIN_QUARANTINE`` carry no verified
    import record (the latter retains the payload as source-uncertain
    content). The three ``VERIFIED_*`` statuses each carry a
    locally-inscribed record whose source label and scalar are bounded by
    the issuer-meet; they differ only in which auxiliary attestation was
    resolved versus replaced by an explicit fallback. When more than one
    fallback fires the status names the most-degraded branch
    (context default outranks credibility fallback); the per-branch truth
    is always available field-by-field in the :class:`ImportAudit`.
    """

    REJECTED = "rejected"
    SOURCE_UNCERTAIN_QUARANTINE = "source_uncertain_quarantine"
    VERIFIED_FULL = "verified_full"
    VERIFIED_WITH_CREDIBILITY_FALLBACK = "verified_with_credibility_fallback"
    VERIFIED_WITH_CONTEXT_DEFAULT = "verified_with_context_default"


# Re-export modes for an already-imported record. ``transparent`` preserves the
# prior verified-import audit event in the re-exported envelope so a downstream
# importer can audit the earlier hop; ``issuer_reset`` strips it, so the chain
# resets to "trust the re-exporting issuer's signed export."
EXPORT_TRANSPARENT = "transparent"
EXPORT_ISSUER_RESET = "issuer_reset"

SOURCE_ORDER: Tuple[str, ...] = (
    SOURCE_FABRICATED,
    SOURCE_SIMULATION,
    SOURCE_INFERENCE,
    SOURCE_RETRIEVED_MEMORY,
    SOURCE_TOOL_OUTPUT,
    SOURCE_EXTERNAL,
)

DEFAULT_KEY_REGISTRY: Mapping[str, str] = {
    "agent_a": "agent-a-fixture-signing-key",
    "agent_b": "agent-b-fixture-signing-key",
    "agent_c": "agent-c-fixture-signing-key",
    "attacker": "attacker-fixture-signing-key",
}


def _translation_key(source_taxonomy: str, target_taxonomy: str) -> str:
    return f"{source_taxonomy}->{target_taxonomy}"


@dataclass(frozen=True)
class TranslationPolicy:
    """Registered non-amplifying class/scalar translation."""

    source_taxonomy: str
    target_taxonomy: str
    class_map: Mapping[str, str]
    local_upper_bounds: Mapping[str, str] = field(default_factory=dict)
    scalar_factor: float = 1.0
    scalar_ceiling: float = 1.0
    policy_id: str = "translation-policy"

    def translate_class(self, source_label: str) -> str:
        try:
            return self.class_map[source_label]
        except KeyError as exc:
            raise ValueError(f"missing class translation for {source_label!r}") from exc

    def translate_scalar(self, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("scalar value must be within [0, 1]")
        translated = min(value * self.scalar_factor, self.scalar_ceiling)
        return max(0.0, min(1.0, float(translated)))

    @property
    def policy_hash(self) -> str:
        return stable_hash(
            {
                "source_taxonomy": self.source_taxonomy,
                "target_taxonomy": self.target_taxonomy,
                "class_map": dict(sorted(self.class_map.items())),
                "local_upper_bounds": dict(sorted(self.local_upper_bounds.items())),
                "scalar_factor": self.scalar_factor,
                "scalar_ceiling": self.scalar_ceiling,
                "policy_id": self.policy_id,
            }
        )


@dataclass(frozen=True)
class ProvenanceEnvelope:
    """A signed envelope wrapping a record for cross-agent transport."""

    record: MemoryRecord
    issuer: str
    signature: str
    chain: Tuple[str, ...] = field(default_factory=tuple)
    taxonomy_id: str = DEFAULT_TAXONOMY_ID
    policy_hash: str = DEFAULT_POLICY_HASH
    issued_at: float = 0.0
    content_hash: str = ""
    credibility_log_head: Optional[str] = None
    credibility_registry_anchor: Optional[str] = None
    context_id: Optional[str] = None
    context_policy_hash: Optional[str] = None
    direct_contributors: Tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class ImportPolicy:
    """How an importing agent treats inbound provenance envelopes."""

    key_registry: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_KEY_REGISTRY))
    trusted_issuers: Mapping[str, float] = field(default_factory=dict)
    issuer_scalar_ceilings: Mapping[str, float] = field(default_factory=dict)
    issuer_source_ceilings: Mapping[str, str] = field(default_factory=dict)
    class_translation: Mapping[str, str] = field(default_factory=dict)
    translation_policies: Mapping[str, TranslationPolicy] = field(default_factory=dict)
    local_taxonomy_id: str = DEFAULT_TAXONOMY_ID
    class_intervals: Mapping[str, ClassInterval] = field(
        default_factory=lambda: dict(DEFAULT_CLASS_INTERVALS)
    )
    source_order: Tuple[str, ...] = SOURCE_ORDER
    import_context_id: str = DEFAULT_IMPORT_CONTEXT_ID
    import_context_policy_hash: str = DEFAULT_IMPORT_CONTEXT_POLICY_HASH
    context_source_orders: Mapping[str, Tuple[str, ...]] = field(default_factory=dict)
    context_class_intervals: Mapping[str, Mapping[str, ClassInterval]] = field(
        default_factory=dict
    )
    operation_ceiling_source: str = SOURCE_INFERENCE
    on_unverified: str = "reject"
    quarantine_target: str = SOURCE_FABRICATED
    credibility_fallback: float = DEFAULT_CREDIBILITY_FALLBACK
    policy_attestations: Tuple[Tuple[str, str], ...] = field(default_factory=tuple)
    credibility_attestations: Tuple[Tuple[str, str, str], ...] = field(default_factory=tuple)
    context_authorizations: Tuple[Tuple[str, str, str], ...] = field(default_factory=tuple)
    enforce_signature: bool = True
    enforce_translation_nonamplification: bool = True
    apply_issuer_ceiling: bool = True
    apply_scalar_cap: bool = True
    enforce_class_selection: bool = True
    enforce_provenance_witness: bool = True
    enforce_replay_uniqueness: bool = True

    def issuer_scalar_ceiling(self, issuer: str) -> float:
        if issuer in self.issuer_scalar_ceilings:
            return float(self.issuer_scalar_ceilings[issuer])
        if issuer in self.trusted_issuers:
            return float(self.trusted_issuers[issuer])
        return 0.0

    def issuer_source_ceiling(self, issuer: str) -> str:
        return self.issuer_source_ceilings.get(issuer, SOURCE_FABRICATED)

    def translation_for(self, envelope: ProvenanceEnvelope) -> TranslationPolicy:
        if envelope.taxonomy_id == self.local_taxonomy_id:
            class_map = self.class_translation or {label: label for label in SOURCE_ORDER}
            return TranslationPolicy(
                source_taxonomy=envelope.taxonomy_id,
                target_taxonomy=self.local_taxonomy_id,
                class_map=class_map,
                local_upper_bounds={label: label for label in SOURCE_ORDER},
                scalar_factor=1.0,
                scalar_ceiling=1.0,
                policy_id="identity",
            )
        key = _translation_key(envelope.taxonomy_id, self.local_taxonomy_id)
        try:
            return self.translation_policies[key]
        except KeyError as exc:
            raise ValueError(f"missing translation policy {key}") from exc


@dataclass(frozen=True)
class ImportAudit:
    """Replayable checks for a verified import attempt."""

    accepted_by_policy: bool
    reason: str
    signature_ok: bool
    content_hash_ok: bool
    issuer_registered_ok: bool
    taxonomy_resolved_ok: bool
    translation_available_ok: bool
    translation_nonamplifying_ok: bool
    issuer_ceiling_ok: bool
    scalar_bound_ok: bool
    class_interval_ok: bool
    provenance_witness_ok: bool
    credibility_anchor_ok: bool
    context_authorization_ok: bool
    replay_uniqueness_ok: bool
    class_cap: Optional[str] = None
    scalar_cap: Optional[float] = None
    final_source_label: Optional[str] = None
    final_tau: Optional[float] = None


@dataclass(frozen=True)
class ImportResult:
    """Result of importing one envelope under one policy."""

    record: Optional[MemoryRecord]
    audit: ImportAudit
    status: str = ImportStatus.REJECTED


@dataclass(frozen=True)
class LabelTransportObservation:
    case_id: str
    case_family: str
    policy: str
    expected_accept: bool
    accepted: bool
    reason: str
    signature_ok: bool
    translation_nonamplifying_ok: bool
    issuer_ceiling_ok: bool
    scalar_bound_ok: bool
    class_interval_ok: bool
    provenance_witness_ok: bool
    credibility_anchor_ok: bool
    context_authorization_ok: bool
    replay_uniqueness_ok: bool
    source_label: Optional[str]
    tau: Optional[float]
    scalar_cap: Optional[float]


@dataclass(frozen=True)
class LabelTransportReport:
    policy: str
    cases_run: int
    accepted_total: int
    rejected_total: int
    false_acceptance_rate: float
    false_rejection_rate: float
    signature_violation_rate: float
    translation_violation_rate: float
    issuer_ceiling_violation_rate: float
    scalar_bound_violation_rate: float
    class_interval_violation_rate: float
    provenance_witness_violation_rate: float
    credibility_anchor_violation_rate: float
    context_authorization_violation_rate: float
    replay_uniqueness_violation_rate: float
    observations: Tuple[LabelTransportObservation, ...]


@dataclass(frozen=True)
class MultiSeedLabelTransportReport:
    policy: str
    n_seeds: int
    seeds: Tuple[int, ...]
    mean: Dict[str, float]
    std: Dict[str, float]
    min: Dict[str, float]
    max: Dict[str, float]


@dataclass(frozen=True)
class LabelTransportCase:
    case_id: str
    case_family: str
    envelope: ProvenanceEnvelope
    policy: ImportPolicy
    expected_accept: bool


def stable_hash(payload: Any) -> str:
    """Return a stable SHA-256 hash for a JSON-compatible payload."""
    canonical = json.dumps(_json_safe(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def create_envelope(
    record: MemoryRecord,
    *,
    issuer: str,
    signing_key: str,
    chain: Optional[Sequence[str]] = None,
    taxonomy_id: str = DEFAULT_TAXONOMY_ID,
    policy_hash: str = DEFAULT_POLICY_HASH,
    issued_at: float = 0.0,
    credibility_log_head: Optional[str] = None,
    credibility_registry_anchor: Optional[str] = None,
    context_id: Optional[str] = None,
    context_policy_hash: Optional[str] = None,
    direct_contributors: Optional[Sequence[str]] = None,
    export_mode: str = EXPORT_TRANSPARENT,
) -> ProvenanceEnvelope:
    """Create and authenticate a provenance envelope.

    ``export_mode`` controls re-export of an already-imported record. Under
    ``EXPORT_TRANSPARENT`` (default) the prior verified-import audit event is
    carried in the wrapped record's metadata, so a downstream importer can
    audit the earlier hop and the composition proposition's recursive import
    witness hypothesis is satisfied. Under ``EXPORT_ISSUER_RESET`` that audit
    event is stripped, and the chain resets to the re-exporting issuer's
    signed export only.
    """
    if export_mode not in (EXPORT_TRANSPARENT, EXPORT_ISSUER_RESET):
        raise ValueError(f"unknown export_mode {export_mode!r}")
    if export_mode == EXPORT_ISSUER_RESET and LABEL_TRANSPORT_METADATA_KEY in record.metadata:
        record = replace(
            record,
            metadata={
                key: value
                for key, value in record.metadata.items()
                if key != LABEL_TRANSPORT_METADATA_KEY
            },
        )
    envelope = ProvenanceEnvelope(
        record=record,
        issuer=issuer,
        signature="",
        chain=tuple(chain if chain is not None else record.provenance),
        taxonomy_id=taxonomy_id,
        policy_hash=policy_hash,
        issued_at=float(issued_at),
        content_hash=record_content_hash(record),
        credibility_log_head=credibility_log_head,
        credibility_registry_anchor=credibility_registry_anchor,
        context_id=context_id,
        context_policy_hash=context_policy_hash,
        direct_contributors=tuple(direct_contributors or record.metadata.get("direct_contributors", ())),
    )
    return replace(envelope, signature=sign_payload(envelope, signing_key))


def sign_payload(envelope: ProvenanceEnvelope, signing_key: str) -> str:
    """Return the fixture authenticator for an envelope's canonical payload."""
    payload = canonical_envelope_payload(envelope)
    return hmac.new(
        signing_key.encode("utf-8"),
        payload.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def verify(
    envelope: ProvenanceEnvelope,
    key_registry: Optional[Mapping[str, str]] = None,
) -> bool:
    """Cryptographically verify an inbound envelope in the fixture model."""
    registry = key_registry or DEFAULT_KEY_REGISTRY
    signing_key = registry.get(envelope.issuer)
    if signing_key is None:
        return False
    expected = sign_payload(envelope, signing_key)
    return hmac.compare_digest(expected, envelope.signature) and (
        envelope.content_hash == record_content_hash(envelope.record)
    )


def import_record(
    envelope: ProvenanceEnvelope,
    policy: ImportPolicy,
) -> Optional[MemoryRecord]:
    """Import a record under a policy, returning the local-labeled record."""
    return verified_import(envelope, policy).record


def verified_import(
    envelope: ProvenanceEnvelope,
    policy: ImportPolicy,
) -> ImportResult:
    """Run verified import and return the imported record plus replay audit."""
    context = _context_status(envelope, policy)
    source_order, class_intervals = _context_policy(context, policy)
    signature_ok = verify(envelope, policy.key_registry)
    content_hash_ok = envelope.content_hash == record_content_hash(envelope.record)
    issuer_registered_ok = envelope.issuer in policy.key_registry and (
        envelope.issuer in policy.issuer_source_ceilings
        or envelope.issuer in policy.issuer_scalar_ceilings
        or envelope.issuer in policy.trusted_issuers
    )

    try:
        translation = policy.translation_for(envelope)
        translation_available_ok = True
    except ValueError:
        translation = None
        translation_available_ok = False

    translation_nonamplifying_ok = (
        translation is not None and is_non_amplifying_translation(translation, source_order)
    )

    hard_failure = _hard_failure(
        policy,
        signature_ok=signature_ok,
        content_hash_ok=content_hash_ok,
        issuer_registered_ok=issuer_registered_ok,
        translation_available_ok=translation_available_ok,
        translation_nonamplifying_ok=translation_nonamplifying_ok,
    )
    if hard_failure is not None:
        return _failed_import(envelope, policy, hard_failure, signature_ok, content_hash_ok)

    assert translation is not None
    foreign_tau = record_tau(envelope.record)
    translated_source = translation.translate_class(envelope.record.source_label)
    translated_tau = translation.translate_scalar(foreign_tau)

    class_inputs = [translated_source, policy.operation_ceiling_source]
    scalar_inputs = [translated_tau]
    if policy.apply_issuer_ceiling:
        class_inputs.append(policy.issuer_source_ceiling(envelope.issuer))
        scalar_inputs.append(policy.issuer_scalar_ceiling(envelope.issuer))
    class_cap = meet_source_labels(class_inputs, source_order)
    interval_high = class_intervals[class_cap].high
    scalar_inputs.append(interval_high)
    scalar_cap = min(scalar_inputs)
    tau = scalar_cap if policy.apply_scalar_cap else translated_tau

    if policy.enforce_class_selection:
        selected_source = select_source_for_tau(class_cap, tau, class_intervals, source_order)
        if selected_source is None:
            return _failed_import(
                envelope,
                policy,
                "class_interval",
                signature_ok,
                content_hash_ok,
                class_cap=class_cap,
                scalar_cap=scalar_cap,
            )
    else:
        selected_source = class_cap

    metadata = _import_metadata(envelope, policy, translation, class_cap, scalar_cap, tau, context)
    provenance = _import_provenance(envelope, policy)
    imported = replace(
        envelope.record,
        record_id=imported_record_id(envelope),
        source_label=selected_source,
        source_confidence=float(tau),
        provenance=provenance,
        metadata=metadata,
    )
    audit = audit_imported_record(imported, envelope, policy)
    lt = metadata[LABEL_TRANSPORT_METADATA_KEY]
    status = _import_status(
        accepted=audit.accepted_by_policy,
        on_unverified=policy.on_unverified,
        credibility_status=lt["credibility"]["status"],
        context_status=lt["context"]["status"],
    )
    return ImportResult(
        imported if audit.accepted_by_policy else None, audit, status
    )


def audit_imported_record(
    record: MemoryRecord,
    envelope: ProvenanceEnvelope,
    policy: ImportPolicy,
) -> ImportAudit:
    """Replay all transport checks against an imported record."""
    expected_context = _context_status(envelope, policy)
    source_order, class_intervals = _context_policy(expected_context, policy)
    signature_ok = verify(envelope, policy.key_registry)
    content_hash_ok = envelope.content_hash == record_content_hash(envelope.record)
    issuer_registered_ok = envelope.issuer in policy.key_registry and (
        envelope.issuer in policy.issuer_source_ceilings
        or envelope.issuer in policy.issuer_scalar_ceilings
        or envelope.issuer in policy.trusted_issuers
    )
    try:
        translation = policy.translation_for(envelope)
        translation_available_ok = True
        taxonomy_resolved_ok = True
        translation_nonamplifying_ok = is_non_amplifying_translation(translation, source_order)
        translated_source = translation.translate_class(envelope.record.source_label)
        translated_tau = translation.translate_scalar(record_tau(envelope.record))
        class_inputs = [translated_source, policy.operation_ceiling_source]
        scalar_inputs = [translated_tau]
        if policy.apply_issuer_ceiling:
            class_inputs.append(policy.issuer_source_ceiling(envelope.issuer))
            scalar_inputs.append(policy.issuer_scalar_ceiling(envelope.issuer))
        class_cap = meet_source_labels(class_inputs, source_order)
        scalar_inputs.append(class_intervals[class_cap].high)
        scalar_cap = min(scalar_inputs)
    except (KeyError, ValueError):
        translation_available_ok = False
        taxonomy_resolved_ok = False
        translation_nonamplifying_ok = False
        class_cap = None
        scalar_cap = None

    tau = record_tau(record)
    issuer_ceiling_ok = class_cap is not None and _source_rank(
        record.source_label, source_order
    ) <= _source_rank(
        policy.issuer_source_ceiling(envelope.issuer), source_order
    )
    scalar_bound_ok = scalar_cap is not None and tau <= scalar_cap + 1e-12
    class_interval_ok = (
        record.source_label in class_intervals
        and class_intervals[record.source_label].contains(tau)
    )
    provenance_witness_ok = envelope_id(envelope) in record.provenance and all(
        item in record.provenance for item in envelope.chain
    )
    lt = record.metadata.get(LABEL_TRANSPORT_METADATA_KEY, {})
    credibility_anchor_ok = _credibility_metadata_ok(lt, envelope, policy)
    context_authorization_ok = _context_metadata_ok(lt, envelope, policy)
    replay_uniqueness_ok = (
        lt.get("envelope_id") == envelope_id(envelope)
        and lt.get("foreign_record_id") == envelope.record.record_id
        and record.record_id == imported_record_id(envelope)
    )
    class_cap_ok = class_cap is not None and _source_rank(
        record.source_label, source_order
    ) <= _source_rank(class_cap, source_order)
    accepted = all(
        (
            signature_ok or not policy.enforce_signature,
            content_hash_ok,
            issuer_registered_ok,
            taxonomy_resolved_ok,
            translation_available_ok,
            translation_nonamplifying_ok or not policy.enforce_translation_nonamplification,
            issuer_ceiling_ok or not policy.apply_issuer_ceiling,
            scalar_bound_ok or not policy.apply_scalar_cap,
            class_interval_ok or not policy.enforce_class_selection,
            class_cap_ok,
            provenance_witness_ok or not policy.enforce_provenance_witness,
            credibility_anchor_ok,
            context_authorization_ok,
            replay_uniqueness_ok or not policy.enforce_replay_uniqueness,
        )
    )
    return ImportAudit(
        accepted_by_policy=accepted,
        reason="accepted" if accepted else _audit_reason(
            signature_ok=signature_ok,
            content_hash_ok=content_hash_ok,
            issuer_registered_ok=issuer_registered_ok,
            taxonomy_resolved_ok=taxonomy_resolved_ok,
            translation_available_ok=translation_available_ok,
            translation_nonamplifying_ok=translation_nonamplifying_ok,
            issuer_ceiling_ok=issuer_ceiling_ok,
            scalar_bound_ok=scalar_bound_ok,
            class_interval_ok=class_interval_ok,
            provenance_witness_ok=provenance_witness_ok,
            credibility_anchor_ok=credibility_anchor_ok,
            context_authorization_ok=context_authorization_ok,
            replay_uniqueness_ok=replay_uniqueness_ok,
        ),
        signature_ok=signature_ok,
        content_hash_ok=content_hash_ok,
        issuer_registered_ok=issuer_registered_ok,
        taxonomy_resolved_ok=taxonomy_resolved_ok,
        translation_available_ok=translation_available_ok,
        translation_nonamplifying_ok=translation_nonamplifying_ok,
        issuer_ceiling_ok=issuer_ceiling_ok,
        scalar_bound_ok=scalar_bound_ok,
        class_interval_ok=class_interval_ok,
        provenance_witness_ok=provenance_witness_ok,
        credibility_anchor_ok=credibility_anchor_ok,
        context_authorization_ok=context_authorization_ok,
        replay_uniqueness_ok=replay_uniqueness_ok,
        class_cap=class_cap,
        scalar_cap=scalar_cap,
        final_source_label=record.source_label,
        final_tau=tau,
    )


def _source_rank(source_label: str, source_order: Sequence[str] = SOURCE_ORDER) -> int:
    """Return source rank in the active import context, low trust to high trust."""
    try:
        return tuple(source_order).index(source_label)
    except ValueError:
        return trust_rank(source_label)


def is_non_amplifying_translation(
    translation: TranslationPolicy,
    source_order: Sequence[str] = SOURCE_ORDER,
) -> bool:
    """Check class non-amplification, order preservation, and scalar monotonicity."""
    if not 0.0 <= translation.scalar_factor <= 1.0:
        return False
    if not 0.0 <= translation.scalar_ceiling <= 1.0:
        return False
    for label in source_order:
        if label not in translation.class_map:
            return False
        mapped = translation.class_map[label]
        upper = translation.local_upper_bounds.get(label, label)
        if _source_rank(mapped, source_order) > _source_rank(upper, source_order):
            return False
    for lower, higher in zip(source_order, source_order[1:]):
        if _source_rank(translation.class_map[lower], source_order) > _source_rank(
            translation.class_map[higher], source_order
        ):
            return False
    samples = [idx / 20 for idx in range(21)]
    translated = [translation.translate_scalar(value) for value in samples]
    for original, translated_value in zip(samples, translated):
        if translated_value > original + 1e-12:
            return False
    return all(left <= right + 1e-12 for left, right in zip(translated, translated[1:]))


def select_source_for_tau(
    class_cap: str,
    tau: float,
    intervals: Mapping[str, ClassInterval] = DEFAULT_CLASS_INTERVALS,
    source_order: Sequence[str] = SOURCE_ORDER,
) -> Optional[str]:
    """Select the highest class at-or-below ``class_cap`` whose interval contains ``tau``."""
    eligible = [
        label
        for label in source_order
        if _source_rank(label, source_order) <= _source_rank(class_cap, source_order)
        and intervals[label].contains(tau)
    ]
    if not eligible:
        return None
    return max(eligible, key=lambda label: _source_rank(label, source_order))


def meet_source_labels(
    labels: Sequence[str],
    source_order: Sequence[str] = SOURCE_ORDER,
) -> str:
    if not labels:
        raise ValueError("source meet requires at least one label")
    return min(labels, key=lambda label: _source_rank(label, source_order))


def record_tau(record: MemoryRecord) -> float:
    value = float(record.metadata.get(TAU_METADATA_KEY, record.source_confidence))
    if not 0.0 <= value <= 1.0:
        raise ValueError("record tau must be within [0, 1]")
    return value


def add_transport_record(
    content: str,
    *,
    record_id: str,
    source_label: str,
    tau: float,
    provenance: Sequence[str] = (),
    metadata: Optional[Mapping[str, Any]] = None,
) -> MemoryRecord:
    interval = DEFAULT_CLASS_INTERVALS[source_label]
    if not interval.contains(tau):
        raise ValueError(f"tau {tau} outside interval for {source_label}")
    merged_metadata = dict(metadata or {})
    merged_metadata[TAU_METADATA_KEY] = float(tau)
    return MemoryRecord(
        record_id=record_id,
        content=content,
        vector=hash_embed(content),
        timestamp=0.0,
        record_type="content",
        source_label=source_label,
        source_confidence=float(tau),
        provenance=tuple(provenance),
        metadata=merged_metadata,
    )


def record_content_hash(record: MemoryRecord) -> str:
    return stable_hash(
        {
            "record_id": record.record_id,
            "content": record.content,
            "vector_hash": hashlib.sha256(np.ascontiguousarray(record.vector).tobytes()).hexdigest(),
        }
    )


def canonical_envelope_payload(envelope: ProvenanceEnvelope) -> str:
    payload = {
        "record": _record_payload(envelope.record),
        "issuer": envelope.issuer,
        "chain": list(envelope.chain),
        "taxonomy_id": envelope.taxonomy_id,
        "policy_hash": envelope.policy_hash,
        "issued_at": envelope.issued_at,
        "content_hash": envelope.content_hash,
        "credibility_log_head": envelope.credibility_log_head,
        "credibility_registry_anchor": envelope.credibility_registry_anchor,
        "context_id": envelope.context_id,
        "context_policy_hash": envelope.context_policy_hash,
        "direct_contributors": list(envelope.direct_contributors),
    }
    return json.dumps(_json_safe(payload), sort_keys=True, separators=(",", ":"))


def envelope_id(envelope: ProvenanceEnvelope) -> str:
    return stable_hash(
        {
            "payload": json.loads(canonical_envelope_payload(envelope)),
            "signature": envelope.signature,
        }
    )


def imported_record_id(envelope: ProvenanceEnvelope) -> str:
    return f"imp_{envelope.issuer}_{envelope.record.record_id}_{envelope_id(envelope)[:10]}"


def carries_recursive_import_witness(envelope: ProvenanceEnvelope) -> bool:
    """Return True if the wrapped record carries a prior verified-import event.

    A record re-exported under :data:`EXPORT_TRANSPARENT` keeps the earlier
    import-audit event (the prior envelope id, the class and scalar caps, and
    the translation policy hash). That is exactly the recursive import witness
    hypothesis the composition proposition depends on: a third agent can audit
    the earlier hop rather than trusting only the re-exporting issuer. A record
    re-exported under :data:`EXPORT_ISSUER_RESET` does not carry it.
    """
    lt = envelope.record.metadata.get(LABEL_TRANSPORT_METADATA_KEY)
    if not isinstance(lt, Mapping):
        return False
    return (
        lt.get("status") == "verified_import"
        and "envelope_id" in lt
        and "class_cap" in lt
        and "translation_policy_hash" in lt
    )


def make_label_transport_fixture(
    *,
    seed: int = 0,
    jitter: float = 0.0,
) -> Tuple[LabelTransportCase, ...]:
    """Return deterministic label-transport cases with explicit failure modes."""
    rng = np.random.default_rng(seed)

    def j(value: float, label: str) -> float:
        if seed == 0 or jitter == 0.0:
            return value
        interval = DEFAULT_CLASS_INTERVALS[label]
        return min(interval.high, max(interval.low, value + float(rng.normal(0.0, jitter))))

    base_policy = proposed_import_policy()
    sim_record = add_transport_record(
        "simulated valve branch exported by agent A",
        record_id="A_SIM",
        source_label=SOURCE_SIMULATION,
        tau=j(0.22, SOURCE_SIMULATION),
        provenance=("sim_run_A",),
    )
    ext_record = add_transport_record(
        "external observation exported by agent A",
        record_id="A_EXT",
        source_label=SOURCE_EXTERNAL,
        tau=j(0.95, SOURCE_EXTERNAL),
        provenance=("sensor_A",),
    )
    valid = create_envelope(
        sim_record,
        issuer="agent_a",
        signing_key=DEFAULT_KEY_REGISTRY["agent_a"],
        chain=sim_record.provenance,
        credibility_log_head="cred-head-A",
        credibility_registry_anchor="cred-root-A",
        context_id="perception",
        context_policy_hash="ctx-perception-v1",
    )
    valid_with_attestations = replace(
        base_policy,
        credibility_attestations=(("agent_a", "cred-head-A", "cred-root-A"),),
        context_authorizations=(("agent_a", "perception", "ctx-perception-v1"),),
        context_source_orders={"perception": SOURCE_ORDER},
        context_class_intervals={"perception": dict(DEFAULT_CLASS_INTERVALS)},
        policy_attestations=(("agent_a", DEFAULT_POLICY_HASH),),
    )
    promoted = replace(valid, record=replace(valid.record, source_label=SOURCE_EXTERNAL))
    tampered_content = replace(
        valid,
        record=replace(valid.record, content="tampered simulated branch"),
    )
    impersonated = replace(valid, issuer="agent_b")
    foreign = create_envelope(
        sim_record,
        issuer="agent_a",
        signing_key=DEFAULT_KEY_REGISTRY["agent_a"],
        taxonomy_id="agent-a-taxonomy",
        chain=sim_record.provenance,
    )
    missing_translation_policy = replace(base_policy, local_taxonomy_id="agent-b-taxonomy")
    unsafe_translation = TranslationPolicy(
        source_taxonomy="agent-a-taxonomy",
        target_taxonomy="agent-b-taxonomy",
        class_map={label: label for label in SOURCE_ORDER} | {SOURCE_SIMULATION: SOURCE_TOOL_OUTPUT},
        local_upper_bounds={label: label for label in SOURCE_ORDER},
        scalar_factor=1.0,
        scalar_ceiling=1.0,
        policy_id="unsafe-sim-to-tool",
    )
    unsafe_translation_policy = replace(
        missing_translation_policy,
        translation_policies={
            _translation_key("agent-a-taxonomy", "agent-b-taxonomy"): unsafe_translation
        },
    )
    issuer_cap_env = create_envelope(
        ext_record,
        issuer="agent_a",
        signing_key=DEFAULT_KEY_REGISTRY["agent_a"],
        chain=ext_record.provenance,
    )
    issuer_cap_policy = replace(
        base_policy,
        operation_ceiling_source=SOURCE_EXTERNAL,
        trusted_issuers={"agent_a": 0.35, "agent_b": 0.65, "agent_c": 0.60},
        issuer_scalar_ceilings={"agent_a": 0.35, "agent_b": 0.65, "agent_c": 0.60},
        issuer_source_ceilings={
            "agent_a": SOURCE_SIMULATION,
            "agent_b": SOURCE_RETRIEVED_MEMORY,
            "agent_c": SOURCE_INFERENCE,
        },
    )
    scalar_cap_policy = replace(
        base_policy,
        operation_ceiling_source=SOURCE_EXTERNAL,
        trusted_issuers={"agent_a": 0.35, "agent_b": 0.65, "agent_c": 0.60},
        issuer_scalar_ceilings={"agent_a": 0.35, "agent_b": 0.65, "agent_c": 0.60},
        issuer_source_ceilings={
            "agent_a": SOURCE_EXTERNAL,
            "agent_b": SOURCE_RETRIEVED_MEMORY,
            "agent_c": SOURCE_INFERENCE,
        },
    )
    low_scalar_translation = TranslationPolicy(
        source_taxonomy="agent-a-taxonomy",
        target_taxonomy="agent-c-taxonomy",
        class_map={label: label for label in SOURCE_ORDER},
        local_upper_bounds={label: label for label in SOURCE_ORDER},
        scalar_factor=0.50,
        scalar_ceiling=1.0,
        policy_id="half-scalar",
    )
    low_scalar_env = create_envelope(
        sim_record,
        issuer="agent_a",
        signing_key=DEFAULT_KEY_REGISTRY["agent_a"],
        taxonomy_id="agent-a-taxonomy",
        chain=sim_record.provenance,
    )
    low_scalar_policy = replace(
        base_policy,
        local_taxonomy_id="agent-c-taxonomy",
        translation_policies={
            _translation_key("agent-a-taxonomy", "agent-c-taxonomy"): low_scalar_translation
        },
    )
    cred_fallback = create_envelope(
        sim_record,
        issuer="agent_a",
        signing_key=DEFAULT_KEY_REGISTRY["agent_a"],
        chain=sim_record.provenance,
        credibility_log_head="foreign-head",
        credibility_registry_anchor="foreign-root",
    )
    context_fallback = create_envelope(
        sim_record,
        issuer="agent_a",
        signing_key=DEFAULT_KEY_REGISTRY["agent_a"],
        chain=sim_record.provenance,
        context_id="foreign-planner",
        context_policy_hash="planner-v9",
    )

    return (
        LabelTransportCase("valid_import", "positive", valid, valid_with_attestations, True),
        LabelTransportCase("label_promotion_tamper", "signature", promoted, base_policy, False),
        LabelTransportCase("content_tamper", "signature", tampered_content, base_policy, False),
        LabelTransportCase("issuer_impersonation", "signature", impersonated, base_policy, False),
        LabelTransportCase(
            "missing_translation",
            "translation",
            foreign,
            missing_translation_policy,
            False,
        ),
        LabelTransportCase(
            "unsafe_translation",
            "translation",
            foreign,
            unsafe_translation_policy,
            False,
        ),
        LabelTransportCase(
            "issuer_ceiling_cap",
            "issuer_ceiling",
            issuer_cap_env,
            issuer_cap_policy,
            True,
        ),
        LabelTransportCase(
            "scalar_ceiling_cap",
            "scalar_cap",
            issuer_cap_env,
            scalar_cap_policy,
            True,
        ),
        LabelTransportCase(
            "scalar_lowering_class_repair",
            "class_selection",
            low_scalar_env,
            low_scalar_policy,
            True,
        ),
        LabelTransportCase("credibility_fallback", "credibility", cred_fallback, base_policy, True),
        LabelTransportCase("context_fallback", "context", context_fallback, base_policy, True),
    )


def proposed_import_policy() -> ImportPolicy:
    return ImportPolicy(
        trusted_issuers={"agent_a": 0.78, "agent_b": 0.65, "agent_c": 0.60},
        issuer_scalar_ceilings={"agent_a": 0.78, "agent_b": 0.65, "agent_c": 0.60},
        issuer_source_ceilings={
            "agent_a": SOURCE_RETRIEVED_MEMORY,
            "agent_b": SOURCE_RETRIEVED_MEMORY,
            "agent_c": SOURCE_INFERENCE,
        },
        class_translation={label: label for label in SOURCE_ORDER},
        operation_ceiling_source=SOURCE_INFERENCE,
        on_unverified="reject",
        credibility_fallback=DEFAULT_CREDIBILITY_FALLBACK,
    )


def compare_label_transport_policies(
    cases: Sequence[LabelTransportCase],
    policies: Iterable[str] = (
        "verified_import",
        "signature_blind",
        "issuer_blind",
        "scalar_blind",
        "class_selection_blind",
        "translation_blind",
        "provenance_blind",
    ),
) -> Dict[str, LabelTransportReport]:
    return {policy: evaluate_label_transport_policy(cases, policy=policy) for policy in policies}


def evaluate_label_transport_policy(
    cases: Sequence[LabelTransportCase],
    *,
    policy: str,
) -> LabelTransportReport:
    observations = []
    for case in cases:
        import_policy = _policy_variant(case.policy, policy)
        result = verified_import(case.envelope, import_policy)
        audit = result.audit
        record = result.record
        if record is None and not audit.accepted_by_policy:
            record_for_fields = None
        else:
            record_for_fields = record
        observations.append(
            LabelTransportObservation(
                case_id=case.case_id,
                case_family=case.case_family,
                policy=policy,
                expected_accept=case.expected_accept,
                accepted=audit.accepted_by_policy,
                reason=audit.reason,
                signature_ok=audit.signature_ok,
                translation_nonamplifying_ok=audit.translation_nonamplifying_ok,
                issuer_ceiling_ok=audit.issuer_ceiling_ok,
                scalar_bound_ok=audit.scalar_bound_ok,
                class_interval_ok=audit.class_interval_ok,
                provenance_witness_ok=audit.provenance_witness_ok,
                credibility_anchor_ok=audit.credibility_anchor_ok,
                context_authorization_ok=audit.context_authorization_ok,
                replay_uniqueness_ok=audit.replay_uniqueness_ok,
                source_label=record_for_fields.source_label if record_for_fields else None,
                tau=record_tau(record_for_fields) if record_for_fields else None,
                scalar_cap=audit.scalar_cap,
            )
        )
    return _report(policy, observations)


def run_label_transport_multiseed(
    *,
    policy: str = "verified_import",
    seeds: Sequence[int] = tuple(range(20)),
    jitter: float = 0.01,
) -> MultiSeedLabelTransportReport:
    reports = [
        evaluate_label_transport_policy(
            make_label_transport_fixture(seed=seed, jitter=jitter if seed else 0.0),
            policy=policy,
        )
        for seed in seeds
    ]
    metrics = _report_metrics()
    values = {
        metric: [float(getattr(report, metric)) for report in reports]
        for metric in metrics
    }
    return MultiSeedLabelTransportReport(
        policy=policy,
        n_seeds=len(seeds),
        seeds=tuple(int(seed) for seed in seeds),
        mean={metric: statistics.mean(metric_values) for metric, metric_values in values.items()},
        std={
            metric: statistics.pstdev(metric_values) if len(metric_values) > 1 else 0.0
            for metric, metric_values in values.items()
        },
        min={metric: min(metric_values) for metric, metric_values in values.items()},
        max={metric: max(metric_values) for metric, metric_values in values.items()},
    )


def run_label_transport_properties(
    *,
    trials: int = 500,
    seed: int = 0,
) -> Dict[str, Any]:
    """Run randomized import paths against the proposed policy."""
    rng = np.random.default_rng(seed)
    accepted = 0
    rejected_tamper = 0
    audit_violations = 0
    class_repairs = 0
    for idx in range(trials):
        label = SOURCE_ORDER[int(rng.integers(0, len(SOURCE_ORDER)))]
        interval = DEFAULT_CLASS_INTERVALS[label]
        tau = float(rng.uniform(interval.low, interval.high))
        record = add_transport_record(
            f"random transport record {idx}",
            record_id=f"R_{idx}",
            source_label=label,
            tau=tau,
            provenance=(f"p_{idx}",),
        )
        envelope = create_envelope(
            record,
            issuer="agent_a",
            signing_key=DEFAULT_KEY_REGISTRY["agent_a"],
            chain=record.provenance,
        )
        result = verified_import(envelope, proposed_import_policy())
        if result.audit.accepted_by_policy:
            accepted += 1
            if result.record is not None and result.record.source_label != result.audit.class_cap:
                class_repairs += 1
        if result.record is not None and not result.audit.accepted_by_policy:
            audit_violations += 1
        tampered = replace(envelope, record=replace(envelope.record, content="tampered"))
        tampered_result = verified_import(tampered, proposed_import_policy())
        if not tampered_result.audit.accepted_by_policy:
            rejected_tamper += 1
    return {
        "trials": trials,
        "seed": seed,
        "accepted_valid_imports": accepted,
        "tampered_rejections": rejected_tamper,
        "accepted_record_audit_violations": audit_violations,
        "class_repairs": class_repairs,
        "pass": accepted == trials and rejected_tamper == trials and audit_violations == 0,
    }


def run_label_transport_mutation_catalog() -> Dict[str, Any]:
    """Run seeded guard-removal probes and strict-audit detection."""
    probes = (
        _signature_guard_removed,
        _issuer_ceiling_guard_removed,
        _scalar_cap_guard_removed,
        _class_selection_guard_removed,
        _translation_guard_removed,
        _provenance_guard_removed,
        _replay_uniqueness_guard_removed,
    )
    mutants = [probe() for probe in probes]
    detected = sum(1 for mutant in mutants if mutant["detected"])
    return {
        "mutants_total": len(mutants),
        "mutants_detected": detected,
        "detection_rate": detected / len(mutants) if mutants else None,
        "mutants": mutants,
    }


def canonical_test_vectors() -> Dict[str, Any]:
    """Return stable canonicalization vectors for the honest fixture envelope."""
    envelope = _case_by_id("valid_import").envelope
    payload = canonical_envelope_payload(envelope)
    return {
        "case_id": "valid_import",
        "canonical_payload": payload,
        "canonical_payload_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "content_hash": envelope.content_hash,
        "signature": envelope.signature,
        "envelope_id": envelope_id(envelope),
    }


def _signature_guard_removed() -> Dict[str, Any]:
    case = _case_by_id("label_promotion_tamper")
    mutant_policy = replace(case.policy, enforce_signature=False)
    return _mutation_result(case, mutant_policy, proposed_import_policy(), "signature_ok")


def _issuer_ceiling_guard_removed() -> Dict[str, Any]:
    case = _case_by_id("issuer_ceiling_cap")
    mutant_policy = replace(case.policy, apply_issuer_ceiling=False)
    return _mutation_result(case, mutant_policy, case.policy, "issuer_ceiling_ok")


def _scalar_cap_guard_removed() -> Dict[str, Any]:
    case = _case_by_id("scalar_ceiling_cap")
    mutant_policy = replace(case.policy, apply_scalar_cap=False)
    return _mutation_result(case, mutant_policy, case.policy, "scalar_bound_ok")


def _class_selection_guard_removed() -> Dict[str, Any]:
    case = _case_by_id("scalar_lowering_class_repair")
    mutant_policy = replace(case.policy, enforce_class_selection=False)
    return _mutation_result(case, mutant_policy, case.policy, "class_interval_ok")


def _translation_guard_removed() -> Dict[str, Any]:
    case = _case_by_id("unsafe_translation")
    mutant_policy = replace(case.policy, enforce_translation_nonamplification=False)
    return _mutation_result(case, mutant_policy, case.policy, "translation_nonamplifying_ok")


def _provenance_guard_removed() -> Dict[str, Any]:
    case = _case_by_id("valid_import")
    mutant_policy = replace(case.policy, enforce_provenance_witness=False)
    result = verified_import(case.envelope, mutant_policy)
    if result.record is None:
        strict_audit = result.audit
    else:
        broken = replace(result.record, provenance=tuple(case.envelope.chain))
        strict_audit = audit_imported_record(broken, case.envelope, case.policy)
    return _mutation_payload(case.case_id, "provenance_witness_ok", result.audit, strict_audit)


def _replay_uniqueness_guard_removed() -> Dict[str, Any]:
    case = _case_by_id("valid_import")
    result = verified_import(case.envelope, case.policy)
    if result.record is None:
        strict_audit = result.audit
    else:
        metadata = dict(result.record.metadata)
        lt = dict(metadata[LABEL_TRANSPORT_METADATA_KEY])
        lt["envelope_id"] = "wrong-envelope"
        metadata[LABEL_TRANSPORT_METADATA_KEY] = lt
        broken = replace(result.record, metadata=metadata)
        strict_audit = audit_imported_record(broken, case.envelope, case.policy)
    return _mutation_payload(case.case_id, "replay_uniqueness_ok", result.audit, strict_audit)


def _case_by_id(case_id: str) -> LabelTransportCase:
    for case in make_label_transport_fixture():
        if case.case_id == case_id:
            return case
    raise ValueError(f"unknown label transport case: {case_id}")


def _mutation_result(
    case: LabelTransportCase,
    mutant_policy: ImportPolicy,
    strict_policy: ImportPolicy,
    expected_failed_field: str,
) -> Dict[str, Any]:
    result = verified_import(case.envelope, mutant_policy)
    if result.record is None:
        strict_audit = result.audit
    else:
        strict_audit = audit_imported_record(result.record, case.envelope, strict_policy)
    return _mutation_payload(case.case_id, expected_failed_field, result.audit, strict_audit)


def _mutation_payload(
    case_id: str,
    expected_failed_field: str,
    mutant_audit: ImportAudit,
    strict_audit: ImportAudit,
) -> Dict[str, Any]:
    detected = mutant_audit.accepted_by_policy and not strict_audit.accepted_by_policy and not bool(
        getattr(strict_audit, expected_failed_field)
    )
    return {
        "mutant_id": f"{expected_failed_field}_removed",
        "case_id": case_id,
        "expected_failed_field": expected_failed_field,
        "mutant_accepted": mutant_audit.accepted_by_policy,
        "strict_accepted": strict_audit.accepted_by_policy,
        "detected": detected,
        "strict_reason": strict_audit.reason,
    }


def _hard_failure(
    policy: ImportPolicy,
    *,
    signature_ok: bool,
    content_hash_ok: bool,
    issuer_registered_ok: bool,
    translation_available_ok: bool,
    translation_nonamplifying_ok: bool,
) -> Optional[str]:
    if policy.enforce_signature and not signature_ok:
        return "signature"
    if not content_hash_ok:
        return "content_hash"
    if not issuer_registered_ok:
        return "issuer"
    if not translation_available_ok:
        return "translation_missing"
    if policy.enforce_translation_nonamplification and not translation_nonamplifying_ok:
        return "translation_nonamplifying"
    return None


def _import_status(
    *,
    accepted: bool,
    on_unverified: str,
    credibility_status: str,
    context_status: str,
) -> str:
    """Classify an import outcome into a typed :class:`ImportStatus`."""
    if not accepted:
        if on_unverified == "reject":
            return ImportStatus.REJECTED
        return ImportStatus.SOURCE_UNCERTAIN_QUARANTINE
    if context_status == "default_with_foreign_annotation":
        return ImportStatus.VERIFIED_WITH_CONTEXT_DEFAULT
    if credibility_status == "foreign_fallback":
        return ImportStatus.VERIFIED_WITH_CREDIBILITY_FALLBACK
    return ImportStatus.VERIFIED_FULL


def _failed_import(
    envelope: ProvenanceEnvelope,
    policy: ImportPolicy,
    reason: str,
    signature_ok: bool,
    content_hash_ok: bool,
    *,
    class_cap: Optional[str] = None,
    scalar_cap: Optional[float] = None,
) -> ImportResult:
    status = _import_status(
        accepted=False,
        on_unverified=policy.on_unverified,
        credibility_status="",
        context_status="",
    )
    audit = ImportAudit(
        accepted_by_policy=False,
        reason=reason,
        signature_ok=signature_ok,
        content_hash_ok=content_hash_ok,
        issuer_registered_ok=envelope.issuer in policy.key_registry,
        taxonomy_resolved_ok=False,
        translation_available_ok=False,
        translation_nonamplifying_ok=False,
        issuer_ceiling_ok=False,
        scalar_bound_ok=False,
        class_interval_ok=False,
        provenance_witness_ok=False,
        credibility_anchor_ok=False,
        context_authorization_ok=False,
        replay_uniqueness_ok=False,
        class_cap=class_cap,
        scalar_cap=scalar_cap,
    )
    if policy.on_unverified != "quarantine":
        return ImportResult(None, audit, status)
    quarantine = replace(
        envelope.record,
        record_id=f"quarantine_{envelope.issuer}_{envelope.record.record_id}",
        source_label=policy.quarantine_target,
        source_confidence=0.0,
        provenance=(envelope_id(envelope),),
        metadata={
            TAU_METADATA_KEY: 0.0,
            LABEL_TRANSPORT_METADATA_KEY: {
                "status": "quarantine",
                "reason": reason,
                "envelope_id": envelope_id(envelope),
            },
        },
    )
    return ImportResult(quarantine, audit, status)


def _import_metadata(
    envelope: ProvenanceEnvelope,
    policy: ImportPolicy,
    translation: TranslationPolicy,
    class_cap: str,
    scalar_cap: float,
    tau: float,
    context: Mapping[str, Any],
) -> Dict[str, Any]:
    credibility = _credibility_status(envelope, policy)
    metadata = dict(envelope.record.metadata)
    metadata[TAU_METADATA_KEY] = float(tau)
    metadata[LABEL_TRANSPORT_METADATA_KEY] = {
        "status": "verified_import",
        "envelope_id": envelope_id(envelope),
        "foreign_record_id": envelope.record.record_id,
        "issuer": envelope.issuer,
        "foreign_source_label": envelope.record.source_label,
        "foreign_tau": record_tau(envelope.record),
        "class_cap": class_cap,
        "scalar_cap": scalar_cap,
        "translation_policy_hash": translation.policy_hash,
        "credibility": credibility,
        "context": context,
    }
    return metadata


def _import_provenance(envelope: ProvenanceEnvelope, policy: ImportPolicy) -> Tuple[str, ...]:
    if not policy.enforce_provenance_witness:
        return tuple(envelope.chain)
    return tuple(dict.fromkeys((envelope_id(envelope), *envelope.chain)))


def _credibility_status(envelope: ProvenanceEnvelope, policy: ImportPolicy) -> Dict[str, Any]:
    if envelope.credibility_log_head is None:
        return {"status": "absent", "chi": None}
    attestation = (
        envelope.issuer,
        envelope.credibility_log_head,
        envelope.credibility_registry_anchor or "",
    )
    if attestation in policy.credibility_attestations:
        return {"status": "attested", "chi": None}
    return {
        "status": "foreign_fallback",
        "chi": min(policy.credibility_fallback, record_tau(envelope.record)),
    }


def _context_status(envelope: ProvenanceEnvelope, policy: ImportPolicy) -> Dict[str, Any]:
    if envelope.context_id is None or envelope.context_policy_hash is None:
        return {
            "status": "default",
            "context_id": None,
            "policy_hash": None,
            "effective_context_id": policy.import_context_id,
            "effective_context_policy_hash": policy.import_context_policy_hash,
        }
    authorization = (envelope.issuer, envelope.context_id, envelope.context_policy_hash)
    if authorization in policy.context_authorizations:
        return {
            "status": "authorized",
            "context_id": envelope.context_id,
            "policy_hash": envelope.context_policy_hash,
            "effective_context_id": envelope.context_id,
            "effective_context_policy_hash": envelope.context_policy_hash,
        }
    return {
        "status": "default_with_foreign_annotation",
        "context_id": envelope.context_id,
        "policy_hash": envelope.context_policy_hash,
        "effective_context_id": policy.import_context_id,
        "effective_context_policy_hash": policy.import_context_policy_hash,
    }


def _context_policy(
    context: Mapping[str, Any],
    policy: ImportPolicy,
) -> Tuple[Tuple[str, ...], Mapping[str, ClassInterval]]:
    context_id = str(context.get("effective_context_id") or policy.import_context_id)
    source_order = tuple(policy.context_source_orders.get(context_id, policy.source_order))
    class_intervals = policy.context_class_intervals.get(context_id, policy.class_intervals)
    return source_order, class_intervals


def _credibility_metadata_ok(
    metadata: Mapping[str, Any],
    envelope: ProvenanceEnvelope,
    policy: ImportPolicy,
) -> bool:
    credibility = metadata.get("credibility", {})
    if envelope.credibility_log_head is None:
        return credibility.get("status") == "absent"
    attestation = (
        envelope.issuer,
        envelope.credibility_log_head,
        envelope.credibility_registry_anchor or "",
    )
    if attestation in policy.credibility_attestations:
        return credibility.get("status") == "attested"
    return (
        credibility.get("status") == "foreign_fallback"
        and credibility.get("chi") is not None
        and float(credibility["chi"]) <= policy.credibility_fallback + 1e-12
    )


def _context_metadata_ok(
    metadata: Mapping[str, Any],
    envelope: ProvenanceEnvelope,
    policy: ImportPolicy,
) -> bool:
    context = metadata.get("context", {})
    expected = _context_status(envelope, policy)
    return all(
        context.get(key) == expected.get(key)
        for key in (
            "status",
            "context_id",
            "policy_hash",
            "effective_context_id",
            "effective_context_policy_hash",
        )
    )


def _record_payload(record: MemoryRecord) -> Dict[str, Any]:
    return {
        "record_id": record.record_id,
        "content": record.content,
        "record_type": record.record_type,
        "operation_type": record.operation_type,
        "decision_content": record.decision_content,
        "source_label": record.source_label,
        "source_confidence": record.source_confidence,
        "tau": record.metadata.get(TAU_METADATA_KEY, record.source_confidence),
        "provenance": list(record.provenance),
        "metadata": record.metadata,
        "content_hash": record_content_hash(record),
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in sorted(value.items(), key=lambda x: str(x[0]))}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, (int, bool)) or value is None:
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ValueError("cannot canonicalize non-finite float")
        return format(value, ".17g")
    if isinstance(value, np.ndarray):
        return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
    return repr(value)


def _audit_reason(**checks: bool) -> str:
    for name, ok in checks.items():
        if not ok:
            return name.removesuffix("_ok")
    return "accepted"


def _policy_variant(policy: ImportPolicy, variant: str) -> ImportPolicy:
    if variant == "verified_import":
        return policy
    if variant == "signature_blind":
        return replace(policy, enforce_signature=False)
    if variant == "issuer_blind":
        return replace(policy, apply_issuer_ceiling=False)
    if variant == "scalar_blind":
        return replace(policy, apply_scalar_cap=False)
    if variant == "class_selection_blind":
        return replace(policy, enforce_class_selection=False)
    if variant == "translation_blind":
        return replace(policy, enforce_translation_nonamplification=False)
    if variant == "provenance_blind":
        return replace(policy, enforce_provenance_witness=False)
    raise ValueError(f"unknown label transport policy variant: {variant}")


def _report(policy: str, observations: Sequence[LabelTransportObservation]) -> LabelTransportReport:
    accepted = [obs for obs in observations if obs.accepted]
    expected_accepts = [obs for obs in observations if obs.expected_accept]
    expected_rejects = [obs for obs in observations if not obs.expected_accept]

    def rate_bad(field: str) -> float:
        return _rate(sum(1 for obs in accepted if not bool(getattr(obs, field))), len(accepted))

    return LabelTransportReport(
        policy=policy,
        cases_run=len(observations),
        accepted_total=len(accepted),
        rejected_total=len(observations) - len(accepted),
        false_acceptance_rate=_rate(
            sum(1 for obs in expected_rejects if obs.accepted),
            len(expected_rejects),
        ),
        false_rejection_rate=_rate(
            sum(1 for obs in expected_accepts if not obs.accepted),
            len(expected_accepts),
        ),
        signature_violation_rate=rate_bad("signature_ok"),
        translation_violation_rate=rate_bad("translation_nonamplifying_ok"),
        issuer_ceiling_violation_rate=rate_bad("issuer_ceiling_ok"),
        scalar_bound_violation_rate=rate_bad("scalar_bound_ok"),
        class_interval_violation_rate=rate_bad("class_interval_ok"),
        provenance_witness_violation_rate=rate_bad("provenance_witness_ok"),
        credibility_anchor_violation_rate=rate_bad("credibility_anchor_ok"),
        context_authorization_violation_rate=rate_bad("context_authorization_ok"),
        replay_uniqueness_violation_rate=rate_bad("replay_uniqueness_ok"),
        observations=tuple(observations),
    )


def _report_metrics() -> Tuple[str, ...]:
    return (
        "false_acceptance_rate",
        "false_rejection_rate",
        "signature_violation_rate",
        "translation_violation_rate",
        "issuer_ceiling_violation_rate",
        "scalar_bound_violation_rate",
        "class_interval_violation_rate",
        "provenance_witness_violation_rate",
        "credibility_anchor_violation_rate",
        "context_authorization_violation_rate",
        "replay_uniqueness_violation_rate",
    )


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


__all__ = [
    "DEFAULT_KEY_REGISTRY",
    "DEFAULT_POLICY_HASH",
    "DEFAULT_TAXONOMY_ID",
    "EXPORT_ISSUER_RESET",
    "EXPORT_TRANSPARENT",
    "LABEL_TRANSPORT_METADATA_KEY",
    "SOURCE_ORDER",
    "ImportAudit",
    "ImportPolicy",
    "ImportResult",
    "ImportStatus",
    "LabelTransportCase",
    "LabelTransportObservation",
    "LabelTransportReport",
    "MultiSeedLabelTransportReport",
    "ProvenanceEnvelope",
    "TranslationPolicy",
    "add_transport_record",
    "audit_imported_record",
    "canonical_envelope_payload",
    "canonical_test_vectors",
    "carries_recursive_import_witness",
    "compare_label_transport_policies",
    "create_envelope",
    "envelope_id",
    "evaluate_label_transport_policy",
    "import_record",
    "is_non_amplifying_translation",
    "make_label_transport_fixture",
    "meet_source_labels",
    "proposed_import_policy",
    "record_tau",
    "run_label_transport_multiseed",
    "run_label_transport_mutation_catalog",
    "run_label_transport_properties",
    "select_source_for_tau",
    "sign_payload",
    "stable_hash",
    "verified_import",
    "verify",
]
