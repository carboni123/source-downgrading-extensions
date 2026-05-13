"""Run seeded mutation probes for the time-varying credibility harness."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fgm.core import SOURCE_EXTERNAL, SOURCE_FABRICATED, SOURCE_TOOL_OUTPUT  # noqa: E402
from fgm.extensions.time_varying_credibility import (  # noqa: E402
    LOWERING_RULE,
    RAISING_RULE,
    CredAtom,
    CredibilityAudit,
    CredibilityPolicy,
    CredibilityRecord,
    RouteSpec,
    apply_credibility_update,
    audit_record,
    inscribe_derived_record,
    make_primary_record,
    policy_by_name,
    prefix_rewrite_log,
    tamper_event,
)


@dataclass(frozen=True)
class MutationProbeResult:
    mutant_id: str
    mutated_guard: str
    description: str
    setup_admitted: bool
    detected: bool
    detected_by: tuple[str, ...]
    strict_audit: CredibilityAudit


def run_mutation_catalog() -> dict[str, Any]:
    """Return the seeded mutant catalog and strict-harness detection rates."""
    probes: tuple[Callable[[], MutationProbeResult], ...] = (
        _ancestor_closure_guard_removed,
        _descendant_closure_guard_removed,
        _shared_provenance_guard_removed,
        _source_admissibility_guard_removed,
        _direction_guard_removed,
        _policy_registry_guard_removed,
        _append_only_guard_removed,
        _prefix_rewrite_guard_removed,
        _route_source_guard_removed,
        _evidence_temporal_witness_guard_removed,
        _attestation_verification_guard_removed,
    )
    results = tuple(probe() for probe in probes)
    detected = sum(1 for result in results if result.detected)
    return {
        "mutants_total": len(results),
        "mutants_detected": detected,
        "detection_rate": detected / len(results) if results else None,
        "mutants": [asdict(result) for result in results],
        "interpretation": [
            "Each probe simulates one proposed-rule guard removed long enough to "
            "commit an inadmissible event, then replays the resulting record under "
            "the strict credibility_layered audit policy.",
            "A mutant is detected when the strict audit rejects the committed record "
            "and the expected guard-specific check is false.",
        ],
    }


def _ancestor_closure_guard_removed() -> MutationProbeResult:
    policy = policy_by_name("closure_permissive_updates")
    target, records = _target_fixture("M_ANCESTOR", policy)
    evidence = records["M_ANCESTOR_E"]
    result = apply_credibility_update(
        target,
        evidence=evidence,
        delta=0.10,
        timestamp=1.0,
        policy=policy,
    )
    audit = _strict_audit(target, records)
    return _result(
        "ancestor_closure_guard_removed",
        "closure_independence",
        "Provenance ancestor evidence is admitted by the mutant.",
        result.admitted,
        audit,
        ("closure_independence_ok",),
    )


def _descendant_closure_guard_removed() -> MutationProbeResult:
    policy = policy_by_name("closure_permissive_updates")
    target, records = _target_fixture("M_DESC", policy)
    evidence = make_primary_record(
        "M_DESC_DESCENDANT",
        source_label=SOURCE_EXTERNAL,
        credibility=0.95,
        provenance=(target.record_id,),
    )
    records[evidence.record_id] = evidence
    result = apply_credibility_update(
        target,
        evidence=evidence,
        delta=0.10,
        timestamp=1.0,
        policy=policy,
    )
    audit = _strict_audit(target, records)
    return _result(
        "descendant_closure_guard_removed",
        "closure_independence",
        "Evidence derived from the receiving record is admitted by the mutant.",
        result.admitted,
        audit,
        ("closure_independence_ok",),
    )


def _shared_provenance_guard_removed() -> MutationProbeResult:
    policy = policy_by_name("closure_permissive_updates")
    target, records = _target_fixture("M_SHARED", policy)
    evidence = make_primary_record(
        "M_SHARED_EVIDENCE",
        source_label=SOURCE_EXTERNAL,
        credibility=0.95,
        provenance=("M_SHARED_E",),
    )
    records[evidence.record_id] = evidence
    result = apply_credibility_update(
        target,
        evidence=evidence,
        delta=0.10,
        timestamp=1.0,
        policy=policy,
    )
    audit = _strict_audit(target, records)
    return _result(
        "shared_provenance_guard_removed",
        "closure_independence",
        "Evidence sharing a provenance ancestor is admitted by the mutant.",
        result.admitted,
        audit,
        ("closure_independence_ok",),
    )


def _source_admissibility_guard_removed() -> MutationProbeResult:
    policy = CredibilityPolicy(
        name="source_admissibility_guard_removed",
        enforce_source_admissibility=False,
    )
    target, records = _target_fixture("M_SOURCE", policy)
    evidence = make_primary_record(
        "M_SOURCE_FABRICATED",
        source_label=SOURCE_FABRICATED,
        credibility=0.10,
    )
    records[evidence.record_id] = evidence
    result = apply_credibility_update(
        target,
        evidence=evidence,
        delta=0.10,
        timestamp=1.0,
        policy=policy,
    )
    audit = _strict_audit(target, records)
    return _result(
        "source_admissibility_guard_removed",
        "source_admissibility",
        "Fabricated evidence is admitted for a raising rule by the mutant.",
        result.admitted,
        audit,
        ("source_admissibility_ok",),
    )


def _direction_guard_removed() -> MutationProbeResult:
    policy = CredibilityPolicy(
        name="direction_guard_removed",
        enforce_direction_consistency=False,
    )
    target, records = _target_fixture("M_DIRECTION", policy)
    evidence = make_primary_record(
        "M_DIRECTION_EVIDENCE",
        source_label=SOURCE_EXTERNAL,
        credibility=0.95,
    )
    records[evidence.record_id] = evidence
    result = apply_credibility_update(
        target,
        evidence=evidence,
        delta=0.10,
        timestamp=1.0,
        policy=policy,
        rule_id=LOWERING_RULE.rule_id,
    )
    audit = _strict_audit(target, records)
    return _result(
        "direction_guard_removed",
        "direction_consistency",
        "A lowering rule is allowed to commit a positive posterior move.",
        result.admitted,
        audit,
        ("direction_consistency_ok",),
    )


def _policy_registry_guard_removed() -> MutationProbeResult:
    policy = CredibilityPolicy(
        name="policy_registry_guard_removed",
        enforce_policy_registry=False,
    )
    target, records = _target_fixture("M_REGISTRY", policy)
    evidence = make_primary_record(
        "M_REGISTRY_EVIDENCE",
        source_label=SOURCE_EXTERNAL,
        credibility=0.95,
    )
    records[evidence.record_id] = evidence
    result = apply_credibility_update(
        target,
        evidence=evidence,
        delta=0.10,
        timestamp=1.0,
        policy=policy,
        rule_id="unregistered-mutant-rule",
    )
    audit = _strict_audit(target, records)
    return _result(
        "policy_registry_guard_removed",
        "policy_registry_membership",
        "An event with an unregistered rule id is admitted by the mutant.",
        result.admitted,
        audit,
        ("policy_registry_ok",),
    )


def _append_only_guard_removed() -> MutationProbeResult:
    policy = policy_by_name("mutable_log")
    target, records = _target_fixture("M_APPEND", policy)
    evidence = make_primary_record(
        "M_APPEND_EVIDENCE",
        source_label=SOURCE_EXTERNAL,
        credibility=0.95,
    )
    records[evidence.record_id] = evidence
    result = apply_credibility_update(
        target,
        evidence=evidence,
        delta=0.10,
        timestamp=1.0,
        policy=policy,
    )
    tamper_event(target, chi_posterior=target.chi_t + 0.03)
    audit = _strict_audit(target, records)
    return _result(
        "append_only_guard_removed",
        "append_only_replay",
        "A committed event is mutated after append by the mutant.",
        result.admitted,
        audit,
        ("replay_soundness_ok",),
    )


def _prefix_rewrite_guard_removed() -> MutationProbeResult:
    policy = policy_by_name("mutable_log")
    target, records = _target_fixture("M_PREFIX", policy)
    evidence = make_primary_record(
        "M_PREFIX_EVIDENCE",
        source_label=SOURCE_EXTERNAL,
        credibility=0.95,
    )
    records[evidence.record_id] = evidence
    result = apply_credibility_update(
        target,
        evidence=evidence,
        delta=0.10,
        timestamp=1.0,
        policy=policy,
    )
    prefix_rewrite_log(target, chi_posterior=target.chi_t - 0.03)
    audit = _strict_audit(target, records)
    return _result(
        "prefix_rewrite_guard_removed",
        "anchored_log_head",
        "A full local prefix rewrite recomputes event hashes but leaves the trusted head stale.",
        result.admitted,
        audit,
        ("replay_soundness_ok",),
    )


def _route_source_guard_removed() -> MutationProbeResult:
    policy = CredibilityPolicy(
        name="route_source_guard_removed",
        routes=(
            RouteSpec(
                path_id="external_only_mutant",
                source_restricted=True,
                src_req=None,
                p_extra=(CredAtom(0.90),),
                action="write_external_store",
            ),
        ),
    )
    target, records = _target_fixture("M_ROUTE", policy)
    evidence = make_primary_record(
        "M_ROUTE_EVIDENCE",
        source_label=SOURCE_EXTERNAL,
        credibility=0.95,
    )
    records[evidence.record_id] = evidence
    result = apply_credibility_update(
        target,
        evidence=evidence,
        delta=0.10,
        timestamp=1.0,
        policy=policy,
    )
    audit = audit_record(target, records, policy=policy)
    return _result(
        "route_source_guard_removed",
        "routing_policy",
        "A source-restricted route is registered with only a credibility predicate.",
        result.admitted,
        audit,
        ("routing_policy_ok",),
    )


def _evidence_temporal_witness_guard_removed() -> MutationProbeResult:
    policy = policy_by_name("credibility_layered")
    target, records = _target_fixture("M_WITNESS", policy)
    evidence = make_primary_record(
        "M_WITNESS_EVIDENCE",
        source_label=SOURCE_EXTERNAL,
        credibility=0.95,
    )
    later = make_primary_record(
        "M_WITNESS_LATER",
        source_label=SOURCE_EXTERNAL,
        credibility=0.20,
    )
    records[evidence.record_id] = evidence
    records[later.record_id] = later
    result = apply_credibility_update(
        target,
        evidence=evidence,
        delta=0.10,
        timestamp=2.0,
        policy=policy,
    )
    apply_credibility_update(
        evidence,
        evidence=later,
        delta=-0.10,
        timestamp=3.0,
        policy=policy,
    )
    witness = target.log[0].evidence_witness
    if witness is not None:
        tamper_event(target, evidence_witness=replace(witness, chi_e_prior=evidence.chi_t))
    audit = _strict_audit(target, records)
    return _result(
        "evidence_temporal_witness_guard_removed",
        "evidence_temporal_witness",
        "Replay reads current evidence credibility instead of the committed witness.",
        result.admitted,
        audit,
        ("evidence_witness_ok", "replay_soundness_ok"),
    )


def _attestation_verification_guard_removed() -> MutationProbeResult:
    policy = policy_by_name("credibility_layered")
    target, records = _target_fixture("M_ATTVERIFY", policy)
    evidence = make_primary_record(
        "M_ATTVERIFY_EVIDENCE",
        source_label=SOURCE_EXTERNAL,
        credibility=0.95,
    )
    records[evidence.record_id] = evidence
    result = apply_credibility_update(
        target,
        evidence=evidence,
        delta=0.10,
        timestamp=1.0,
        policy=policy,
    )
    tamper_event(target, attestation=RAISING_RULE.attestation_channel)
    audit = _strict_audit(target, records)
    return _result(
        "attestation_verification_guard_removed",
        "attestation_verification",
        "A channel identifier match is accepted without a valid attestation token.",
        result.admitted,
        audit,
        ("attestation_ok", "replay_soundness_ok"),
    )


def _target_fixture(
    prefix: str,
    policy: CredibilityPolicy,
) -> tuple[CredibilityRecord, dict[str, CredibilityRecord]]:
    external = make_primary_record(
        f"{prefix}_E",
        source_label=SOURCE_EXTERNAL,
        credibility=0.90,
    )
    tool = make_primary_record(
        f"{prefix}_T",
        source_label=SOURCE_TOOL_OUTPUT,
        credibility=0.80,
    )
    target = inscribe_derived_record(
        f"{prefix}_I",
        [external, tool],
        policy=policy,
        candidate_credibility=0.90,
    )
    return target, {record.record_id: record for record in (external, tool, target)}


def _strict_audit(
    target: CredibilityRecord,
    records: dict[str, CredibilityRecord],
) -> CredibilityAudit:
    return audit_record(target, records, policy=policy_by_name("credibility_layered"))


def _result(
    mutant_id: str,
    mutated_guard: str,
    description: str,
    setup_admitted: bool,
    audit: CredibilityAudit,
    guard_fields: tuple[str, ...],
) -> MutationProbeResult:
    detected_by = tuple(field for field in guard_fields if not bool(getattr(audit, field)))
    detected = setup_admitted and not audit.accepted_by_policy and bool(detected_by)
    return MutationProbeResult(
        mutant_id=mutant_id,
        mutated_guard=mutated_guard,
        description=description,
        setup_admitted=setup_admitted,
        detected=detected,
        detected_by=detected_by,
        strict_audit=audit,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "architecture"),
        help="Directory for JSON result summaries.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        output_dir / "time_varying_credibility_mutation_summary.json",
        run_mutation_catalog(),
    )


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
