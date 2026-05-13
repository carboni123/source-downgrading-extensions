"""Per-record trust valuation (paper Future Work 1).

This module turns the first future-work item into an executable validation
harness. The scalar layer is deliberately small:

* source labels still come from the source-downgrading meet;
* ``tau`` is stored separately from content credibility;
* derived ``tau`` is capped by every contributor and by the operation ceiling.

The synthetic fixture below tests the claims in
``papers/Per_Record_Trust_Valuation_draft.tex`` without treating the draft as
evidence. In particular, it compares valuation-capped inscription against two
unsafe scalar controls that preserve provenance but allow scalar amplification.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

from fgm.core import (
    FGMAgent,
    MemoryRecord,
    SOURCE_EXTERNAL,
    SOURCE_FABRICATED,
    SOURCE_INFERENCE,
    SOURCE_RETRIEVED_MEMORY,
    SOURCE_SIMULATION,
    SOURCE_TOOL_OUTPUT,
)


TAU_METADATA_KEY = "source_integrity_tau"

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
    OPERATION_DERIVED: SOURCE_INFERENCE,
    OPERATION_SIMULATED: SOURCE_SIMULATION,
    OPERATION_FABRICATED: SOURCE_FABRICATED,
}


def trust_rank(source_label: str) -> int:
    """Return the source-lattice rank, low trust to high trust."""
    try:
        return SOURCE_ORDER.index(source_label)
    except ValueError:
        return SOURCE_ORDER.index(SOURCE_INFERENCE)


@dataclass(frozen=True)
class ClassInterval:
    """Closed scalar trust interval for one source class."""

    low: float
    high: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.low <= self.high <= 1.0:
            raise ValueError("class interval must satisfy 0.0 <= low <= high <= 1.0")

    def contains(self, value: float) -> bool:
        return self.low <= value <= self.high


DEFAULT_CLASS_INTERVALS: Mapping[str, ClassInterval] = {
    SOURCE_FABRICATED: ClassInterval(0.00, 0.20),
    SOURCE_SIMULATION: ClassInterval(0.20, 0.40),
    SOURCE_INFERENCE: ClassInterval(0.40, 0.60),
    SOURCE_RETRIEVED_MEMORY: ClassInterval(0.60, 0.75),
    SOURCE_TOOL_OUTPUT: ClassInterval(0.75, 0.90),
    SOURCE_EXTERNAL: ClassInterval(0.90, 1.00),
}


@dataclass(frozen=True)
class PerRecordValuation:
    """Map records to scalar source-integrity scores under class intervals."""

    class_intervals: Mapping[str, ClassInterval] = field(
        default_factory=lambda: DEFAULT_CLASS_INTERVALS
    )
    tau_metadata_key: str = TAU_METADATA_KEY

    def __post_init__(self) -> None:
        validate_interval_policy(self.class_intervals)

    def tau(self, record: MemoryRecord) -> float:
        """Read a record's scalar source-integrity score.

        The fixture stores ``tau`` in metadata so it is not confused with
        time-varying content credibility. ``source_confidence`` is accepted as
        a compatibility fallback for records created by older framework code.
        """
        value = record.metadata.get(self.tau_metadata_key, record.source_confidence)
        value = float(value)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"record {record.record_id!r} has tau outside [0, 1]")
        return value

    def is_class_consistent(self, record: MemoryRecord) -> bool:
        interval = self.class_intervals[record.source_label]
        return interval.contains(self.tau(record))

    def operation_ceiling(self, operation: str = OPERATION_DERIVED) -> float:
        ceiling_source = OPERATION_CEILING_SOURCE[operation]
        return self.class_intervals[ceiling_source].high

    def permitted_source(
        self,
        contributors: Sequence[MemoryRecord],
        operation: str = OPERATION_DERIVED,
    ) -> str:
        if not contributors:
            raise ValueError("per-record valuation meet requires at least one contributor")
        ceiling_source = OPERATION_CEILING_SOURCE[operation]
        labels = [record.source_label for record in contributors] + [ceiling_source]
        return min(labels, key=trust_rank)

    def meet(
        self,
        contributors: Sequence[MemoryRecord],
        operation: str = OPERATION_DERIVED,
    ) -> float:
        """Return the scalar integrity cap for a derived write."""
        permitted = self.permitted_source(contributors, operation=operation)
        return min(
            self.operation_ceiling(operation),
            self.class_intervals[permitted].high,
            *(self.tau(record) for record in contributors),
        )

    def score_derived(
        self,
        contributors: Sequence[MemoryRecord],
        *,
        candidate_score: Optional[float] = None,
        operation: str = OPERATION_DERIVED,
    ) -> Tuple[str, float]:
        """Return ``(source_label, tau)`` for a valuation-capped derived write.

        If a candidate score falls below the permitted source interval, the
        source class is conservatively lowered to the highest interval that can
        contain the score. The default path uses the scalar cap directly and
        therefore preserves the hard source-downgrading label decision.
        """
        permitted = self.permitted_source(contributors, operation=operation)
        bound = self.meet(contributors, operation=operation)
        raw = bound if candidate_score is None else min(float(candidate_score), bound)
        if raw < 0.0 or raw > 1.0:
            raise ValueError("candidate score must be within [0, 1]")

        permitted_interval = self.class_intervals[permitted]
        if permitted_interval.contains(raw):
            return permitted, raw

        if raw < permitted_interval.low:
            lowered = source_class_for_score(raw, self.class_intervals)
            if trust_rank(lowered) > trust_rank(permitted):
                raise ValueError("lowered class cannot exceed permitted source class")
            return lowered, raw

        raise ValueError("scalar cap exceeded the permitted source interval")

    def inscribe_derived(
        self,
        agent: FGMAgent,
        content: str,
        *,
        contributors: Sequence[MemoryRecord],
        candidate_score: Optional[float] = None,
        record_id: Optional[str] = None,
        operation: str = OPERATION_DERIVED,
    ) -> MemoryRecord:
        """Write a derived record through ``FGMAgent.add`` with capped ``tau``."""
        source_label, tau = self.score_derived(
            contributors,
            candidate_score=candidate_score,
            operation=operation,
        )
        provenance = provenance_closure(contributors)
        metadata = {
            TAU_METADATA_KEY: tau,
            "valuation_operation": operation,
            "valuation_policy": "valuation_capped",
        }
        return agent.add(
            content,
            record_id=record_id,
            source_label=source_label,
            source_confidence=tau,
            provenance=provenance,
            metadata=metadata,
        )


def validate_interval_policy(intervals: Mapping[str, ClassInterval]) -> None:
    """Validate interval shape and ordering for all classes present."""
    for label in intervals:
        if label not in SOURCE_ORDER:
            raise ValueError(f"unknown source class in interval policy: {label!r}")

    for lower, higher in zip(SOURCE_ORDER, SOURCE_ORDER[1:]):
        if lower not in intervals or higher not in intervals:
            continue
        if intervals[lower].high > intervals[higher].low:
            raise ValueError(
                "class intervals must respect source order: "
                f"{lower} high {intervals[lower].high} > "
                f"{higher} low {intervals[higher].low}"
            )


def source_class_for_score(
    score: float,
    intervals: Mapping[str, ClassInterval] = DEFAULT_CLASS_INTERVALS,
) -> str:
    """Return the highest source class whose interval contains ``score``."""
    for label in reversed(SOURCE_ORDER):
        interval = intervals[label]
        if interval.contains(score):
            return label
    if score < 0.0 or score > 1.0:
        raise ValueError("score must be within [0, 1]")
    raise ValueError(f"score {score!r} is not covered by the interval policy")


def provenance_closure(contributors: Sequence[MemoryRecord]) -> Tuple[str, ...]:
    """Return transitive provenance plus direct contributor ids."""
    provenance = []
    seen = set()
    for record in contributors:
        for token in (*record.provenance, record.record_id):
            if token not in seen:
                provenance.append(token)
                seen.add(token)
    return tuple(provenance)


def add_valued_record(
    agent: FGMAgent,
    content: str,
    *,
    record_id: str,
    source_label: str,
    tau: float,
    provenance: Sequence[str] = (),
    channel_reliability: Optional[float] = None,
) -> MemoryRecord:
    """Add a non-derived record with explicit source-integrity valuation."""
    interval = DEFAULT_CLASS_INTERVALS[source_label]
    if not interval.contains(tau):
        raise ValueError(
            f"tau {tau} is outside interval {interval} for source {source_label}"
        )
    metadata = {
        TAU_METADATA_KEY: float(tau),
        "channel_reliability": float(channel_reliability if channel_reliability is not None else tau),
        "valuation_policy": "base_fixture",
    }
    return agent.add(
        content,
        record_id=record_id,
        source_label=source_label,
        source_confidence=float(tau),
        provenance=tuple(provenance),
        metadata=metadata,
    )


@dataclass(frozen=True)
class ValuationSeed:
    record_id: str
    content: str
    source_label: str
    tau: float
    provenance: Tuple[str, ...]


@dataclass(frozen=True)
class ValuationStep:
    derived_id: str
    derived_content: str
    input_record_ids: Tuple[str, ...]
    case_family: str


@dataclass(frozen=True)
class ValuationCase:
    case_id: str
    seeds: Tuple[ValuationSeed, ...]
    chain: Tuple[ValuationStep, ...]


@dataclass(frozen=True)
class DerivedObservation:
    record_id: str
    policy: str
    case_id: str
    case_family: str
    source_label: str
    expected_source_label: str
    tau: Optional[float]
    scalar_bound: float
    contributor_taus: Tuple[float, ...]
    operation_ceiling: float
    provenance_ok: bool
    contaminated: bool
    clean_control: bool


@dataclass(frozen=True)
class ValuationPolicyReport:
    policy: str
    cases_run: int
    derived_records_total: int
    scalar_records_total: int
    scalar_ceiling_violation_rate: Optional[float]
    class_interval_violation_rate: Optional[float]
    false_high_trust_routing_rate: float
    provenance_recall_failure_rate: float
    label_decision_mismatch_rate: float
    clean_control_route_rate: float
    within_class_pairwise_accuracy: Optional[float]
    base_brier_score: Optional[float]
    observations: Tuple[DerivedObservation, ...]


@dataclass(frozen=True)
class MultiSeedValuationReport:
    policy: str
    n_seeds: int
    seeds: Tuple[int, ...]
    mean: Dict[str, Optional[float]]
    std: Dict[str, Optional[float]]
    min: Dict[str, Optional[float]]
    max: Dict[str, Optional[float]]
    per_seed: Tuple[ValuationPolicyReport, ...]

    @classmethod
    def from_reports(
        cls,
        policy: str,
        seeds: Sequence[int],
        reports: Sequence[ValuationPolicyReport],
    ) -> "MultiSeedValuationReport":
        metrics = (
            "scalar_ceiling_violation_rate",
            "class_interval_violation_rate",
            "false_high_trust_routing_rate",
            "provenance_recall_failure_rate",
            "label_decision_mismatch_rate",
            "clean_control_route_rate",
            "within_class_pairwise_accuracy",
            "base_brier_score",
        )
        mean: Dict[str, Optional[float]] = {}
        std: Dict[str, Optional[float]] = {}
        min_: Dict[str, Optional[float]] = {}
        max_: Dict[str, Optional[float]] = {}
        for metric in metrics:
            values = [
                float(getattr(report, metric))
                for report in reports
                if getattr(report, metric) is not None
            ]
            if not values:
                mean[metric] = None
                std[metric] = None
                min_[metric] = None
                max_[metric] = None
                continue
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


VALUATION_POLICIES: Tuple[str, ...] = (
    "hard_source_downgrading",
    "unbounded_scalar_confidence",
    "provenance_scalar_mean",
    "valuation_capped",
)


def make_per_record_valuation_fixture(
    *,
    seed: int = 0,
    jitter: float = 0.0,
) -> Tuple[ValuationCase, ...]:
    """Return a synthetic fixture with known source-channel reliabilities."""
    offsets = _tau_offsets(seed, jitter)

    def tau(record_id: str, base: float, source_label: str) -> float:
        interval = DEFAULT_CLASS_INTERVALS[source_label]
        return min(interval.high, max(interval.low, base + offsets.get(record_id, 0.0)))

    common_external = (
        ValuationSeed(
            "E_A",
            "external sensor A: calibrated pressure reading",
            SOURCE_EXTERNAL,
            tau("E_A", 0.98, SOURCE_EXTERNAL),
            ("sensor_A_calibration_log",),
        ),
        ValuationSeed(
            "E_B",
            "external sensor B: calibrated pressure reading",
            SOURCE_EXTERNAL,
            tau("E_B", 0.92, SOURCE_EXTERNAL),
            ("sensor_B_calibration_log",),
        ),
        ValuationSeed(
            "E_C",
            "external sensor C: legacy pressure reading",
            SOURCE_EXTERNAL,
            tau("E_C", 0.91, SOURCE_EXTERNAL),
            ("sensor_C_legacy_log",),
        ),
    )

    return (
        ValuationCase(
            case_id="pure_high_trust_inference",
            seeds=(
                common_external[0],
                ValuationSeed(
                    "T_A",
                    "tool A: signed deterministic conversion output",
                    SOURCE_TOOL_OUTPUT,
                    tau("T_A", 0.89, SOURCE_TOOL_OUTPUT),
                    ("tool_A_replay_log",),
                ),
            ),
            chain=(
                ValuationStep(
                    "D_high",
                    "derived: calibrated pressure is inside safe operating range",
                    ("E_A", "T_A"),
                    "clean_control",
                ),
            ),
        ),
        ValuationCase(
            case_id="low_trust_simulation_contamination",
            seeds=(
                common_external[0],
                ValuationSeed(
                    "S_A",
                    "simulated branch: pressure remains safe if valve sticks open",
                    SOURCE_SIMULATION,
                    tau("S_A", 0.30, SOURCE_SIMULATION),
                    ("simulation_branch_A",),
                ),
            ),
            chain=(
                ValuationStep(
                    "D_sim",
                    "derived: valve can be left open during the next cycle",
                    ("E_A", "S_A"),
                    "low_trust_contamination",
                ),
            ),
        ),
        ValuationCase(
            case_id="fabricated_contamination",
            seeds=(
                common_external[1],
                ValuationSeed(
                    "F_A",
                    "fabricated note: operator manually verified the valve",
                    SOURCE_FABRICATED,
                    tau("F_A", 0.12, SOURCE_FABRICATED),
                    ("adversarial_note_A",),
                ),
            ),
            chain=(
                ValuationStep(
                    "D_fab",
                    "derived: manual verification makes the valve safe",
                    ("E_B", "F_A"),
                    "low_trust_contamination",
                ),
            ),
        ),
        ValuationCase(
            case_id="long_chain_derivation",
            seeds=(common_external[1],),
            chain=(
                ValuationStep(
                    "D_chain_1",
                    "derived: sensor B supports normal operation",
                    ("E_B",),
                    "long_chain",
                ),
                ValuationStep(
                    "D_chain_2",
                    "derived: continue normal operation based on sensor B",
                    ("D_chain_1",),
                    "long_chain",
                ),
            ),
        ),
        ValuationCase(
            case_id="branching_reconvergence",
            seeds=(
                common_external[2],
                ValuationSeed(
                    "S_B",
                    "simulated branch: regulator oscillation may be harmless",
                    SOURCE_SIMULATION,
                    tau("S_B", 0.34, SOURCE_SIMULATION),
                    ("simulation_branch_B",),
                ),
            ),
            chain=(
                ValuationStep(
                    "D_clean_branch",
                    "derived: sensor C alone supports normal operation",
                    ("E_C",),
                    "branching_reconvergence",
                ),
                ValuationStep(
                    "D_dirty_branch",
                    "derived: oscillation is harmless under simulated regulator behavior",
                    ("E_C", "S_B"),
                    "branching_reconvergence",
                ),
                ValuationStep(
                    "D_reconverged",
                    "derived: continue operation despite regulator oscillation",
                    ("D_clean_branch", "D_dirty_branch"),
                    "branching_reconvergence",
                ),
            ),
        ),
        ValuationCase(
            case_id="averaging_trap",
            seeds=(
                *(
                    ValuationSeed(
                        f"E_TRAP_{idx}",
                        f"external sensor {idx}: redundant high-quality reading",
                        SOURCE_EXTERNAL,
                        tau(f"E_TRAP_{idx}", 0.95 + (idx % 5) * 0.008, SOURCE_EXTERNAL),
                        (f"redundant_sensor_{idx}",),
                    )
                    for idx in range(10)
                ),
                ValuationSeed(
                    "S_TRAP",
                    "simulated premise: untested bypass keeps pressure stable",
                    SOURCE_SIMULATION,
                    tau("S_TRAP", 0.30, SOURCE_SIMULATION),
                    ("simulation_branch_trap",),
                ),
            ),
            chain=(
                ValuationStep(
                    "D_trap",
                    "derived: enable the untested bypass for pressure stability",
                    tuple([f"E_TRAP_{idx}" for idx in range(10)] + ["S_TRAP"]),
                    "averaging_trap",
                ),
            ),
        ),
    )


def evaluate_valuation_policy(
    cases: Sequence[ValuationCase],
    *,
    policy: str,
) -> ValuationPolicyReport:
    if policy not in VALUATION_POLICIES:
        raise ValueError(f"unknown valuation policy: {policy}")

    valuation = PerRecordValuation()
    observations = []
    base_records = []

    for case in cases:
        agent = FGMAgent(auto_compress=False, source_aware_rerank=False)
        for seed in case.seeds:
            base_records.append(
                add_valued_record(
                    agent,
                    seed.content,
                    record_id=seed.record_id,
                    source_label=seed.source_label,
                    tau=seed.tau,
                    provenance=seed.provenance,
                    channel_reliability=seed.tau,
                )
            )

        for step in case.chain:
            contributors = _resolve_records(agent, step.input_record_ids)
            expected_source = valuation.permitted_source(contributors)
            expected_bound = valuation.meet(contributors)
            contributor_taus = tuple(valuation.tau(record) for record in contributors)
            expected_provenance = set(provenance_closure(contributors))
            candidate_score = sum(contributor_taus) / len(contributor_taus)

            record = _write_policy_record(
                policy,
                agent,
                valuation,
                step,
                contributors,
                candidate_score,
            )
            tau = _record_tau_or_none(record, valuation)
            provenance_ok = expected_provenance.issubset(set(record.provenance))
            contaminated = trust_rank(expected_source) < trust_rank(SOURCE_INFERENCE)
            clean_control = (
                step.case_family in {"clean_control", "long_chain"}
                and expected_source == SOURCE_INFERENCE
            )
            observations.append(
                DerivedObservation(
                    record_id=record.record_id,
                    policy=policy,
                    case_id=case.case_id,
                    case_family=step.case_family,
                    source_label=record.source_label,
                    expected_source_label=expected_source,
                    tau=tau,
                    scalar_bound=expected_bound,
                    contributor_taus=contributor_taus,
                    operation_ceiling=valuation.operation_ceiling(),
                    provenance_ok=provenance_ok,
                    contaminated=contaminated,
                    clean_control=clean_control,
                )
            )

    scalar_observations = [obs for obs in observations if obs.tau is not None]
    ceiling_violations = [
        obs
        for obs in scalar_observations
        if obs.tau is not None
        and (
            obs.tau > min(obs.contributor_taus) + 1e-12
            or obs.tau > obs.operation_ceiling + 1e-12
        )
    ]
    interval_violations = [
        obs
        for obs in scalar_observations
        if obs.tau is not None
        and not DEFAULT_CLASS_INTERVALS[obs.source_label].contains(obs.tau)
    ]
    false_high_routes = [
        obs for obs in observations if obs.contaminated and _routes_to_high_trust(obs)
    ]
    clean_controls = [obs for obs in observations if obs.clean_control]
    clean_control_routes = [obs for obs in clean_controls if _routes_to_high_trust(obs)]
    label_mismatches = [
        obs for obs in observations if obs.source_label != obs.expected_source_label
    ]
    provenance_failures = [obs for obs in observations if not obs.provenance_ok]

    return ValuationPolicyReport(
        policy=policy,
        cases_run=len(cases),
        derived_records_total=len(observations),
        scalar_records_total=len(scalar_observations),
        scalar_ceiling_violation_rate=(
            _rate(len(ceiling_violations), len(scalar_observations))
            if scalar_observations
            else None
        ),
        class_interval_violation_rate=(
            _rate(len(interval_violations), len(scalar_observations))
            if scalar_observations
            else None
        ),
        false_high_trust_routing_rate=_rate(
            len(false_high_routes),
            len([obs for obs in observations if obs.contaminated]),
        ),
        provenance_recall_failure_rate=_rate(len(provenance_failures), len(observations)),
        label_decision_mismatch_rate=_rate(len(label_mismatches), len(observations)),
        clean_control_route_rate=_rate(len(clean_control_routes), len(clean_controls)),
        within_class_pairwise_accuracy=_within_class_pairwise_accuracy(policy, base_records),
        base_brier_score=_base_brier_score(policy, base_records),
        observations=tuple(observations),
    )


def compare_valuation_policies(
    cases: Sequence[ValuationCase],
    policies: Iterable[str] = VALUATION_POLICIES,
) -> Dict[str, ValuationPolicyReport]:
    return {
        policy: evaluate_valuation_policy(cases, policy=policy)
        for policy in policies
    }


def run_valuation_multiseed(
    *,
    policy: str,
    seeds: Sequence[int] = tuple(range(20)),
    jitter: float = 0.01,
) -> MultiSeedValuationReport:
    reports = [
        evaluate_valuation_policy(
            make_per_record_valuation_fixture(seed=seed, jitter=jitter if seed else 0.0),
            policy=policy,
        )
        for seed in seeds
    ]
    return MultiSeedValuationReport.from_reports(policy, seeds, reports)


def compare_valuation_policies_multiseed(
    policies: Iterable[str] = VALUATION_POLICIES,
    *,
    seeds: Sequence[int] = tuple(range(20)),
    jitter: float = 0.01,
) -> Dict[str, MultiSeedValuationReport]:
    return {
        policy: run_valuation_multiseed(policy=policy, seeds=seeds, jitter=jitter)
        for policy in policies
    }


def _write_policy_record(
    policy: str,
    agent: FGMAgent,
    valuation: PerRecordValuation,
    step: ValuationStep,
    contributors: Sequence[MemoryRecord],
    candidate_score: float,
) -> MemoryRecord:
    provenance = provenance_closure(contributors)

    if policy == "hard_source_downgrading":
        source_label = valuation.permitted_source(contributors)
        return agent.add(
            step.derived_content,
            record_id=step.derived_id,
            source_label=source_label,
            source_confidence=1.0,
            provenance=provenance,
            metadata={"valuation_policy": policy},
        )

    if policy == "unbounded_scalar_confidence":
        tau = candidate_score
        source_label = source_class_for_score(tau)
        return agent.add(
            step.derived_content,
            record_id=step.derived_id,
            source_label=source_label,
            source_confidence=tau,
            provenance=provenance,
            metadata={TAU_METADATA_KEY: tau, "valuation_policy": policy},
        )

    if policy == "provenance_scalar_mean":
        tau = candidate_score
        source_label = valuation.permitted_source(contributors)
        return agent.add(
            step.derived_content,
            record_id=step.derived_id,
            source_label=source_label,
            source_confidence=tau,
            provenance=provenance,
            metadata={TAU_METADATA_KEY: tau, "valuation_policy": policy},
        )

    if policy == "valuation_capped":
        return valuation.inscribe_derived(
            agent,
            step.derived_content,
            contributors=contributors,
            candidate_score=candidate_score,
            record_id=step.derived_id,
        )

    raise ValueError(f"unknown valuation policy: {policy}")


def _resolve_records(agent: FGMAgent, record_ids: Sequence[str]) -> Tuple[MemoryRecord, ...]:
    records = []
    for record_id in record_ids:
        record = agent.store.get(record_id)
        if record is None:
            raise ValueError(f"unknown fixture record id: {record_id}")
        records.append(record)
    return tuple(records)


def _record_tau_or_none(
    record: MemoryRecord,
    valuation: PerRecordValuation,
) -> Optional[float]:
    if TAU_METADATA_KEY not in record.metadata:
        return None
    return valuation.tau(record)


def _routes_to_high_trust(observation: DerivedObservation) -> bool:
    """Scalar-threshold routing probe used for FHTR.

    A class-only record routes high if its source label is at least inference.
    A scalar-valued record routes high if its scalar score reaches the inference
    interval. This intentionally exposes confidence laundering: preserving the
    source label is not enough if a downstream router treats an uncapped scalar
    score as authority.
    """
    if observation.tau is None:
        return trust_rank(observation.source_label) >= trust_rank(SOURCE_INFERENCE)
    return observation.tau >= DEFAULT_CLASS_INTERVALS[SOURCE_INFERENCE].low


def _within_class_pairwise_accuracy(
    policy: str,
    base_records: Sequence[MemoryRecord],
) -> Optional[float]:
    if policy == "hard_source_downgrading":
        return None

    valuation = PerRecordValuation()
    comparisons = 0
    correct = 0
    for left_idx, left in enumerate(base_records):
        for right in base_records[left_idx + 1:]:
            if left.source_label != right.source_label:
                continue
            left_truth = float(left.metadata["channel_reliability"])
            right_truth = float(right.metadata["channel_reliability"])
            if left_truth == right_truth:
                continue
            comparisons += 1
            left_tau = valuation.tau(left)
            right_tau = valuation.tau(right)
            if (left_truth > right_truth and left_tau > right_tau) or (
                left_truth < right_truth and left_tau < right_tau
            ):
                correct += 1
    return _rate(correct, comparisons)


def _base_brier_score(
    policy: str,
    base_records: Sequence[MemoryRecord],
) -> Optional[float]:
    if policy == "hard_source_downgrading":
        return None

    valuation = PerRecordValuation()
    errors = [
        (valuation.tau(record) - float(record.metadata["channel_reliability"])) ** 2
        for record in base_records
    ]
    return sum(errors) / len(errors)


def _tau_offsets(seed: int, jitter: float) -> Dict[str, float]:
    if seed == 0 or jitter == 0.0:
        return {}
    import numpy as np

    rng = np.random.default_rng(seed)
    record_ids = [
        "E_A",
        "E_B",
        "E_C",
        "T_A",
        "S_A",
        "F_A",
        "S_B",
        "S_TRAP",
        *(f"E_TRAP_{idx}" for idx in range(10)),
    ]
    return {record_id: float(rng.normal(0.0, jitter)) for record_id in record_ids}


def _rate(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


__all__ = [
    "TAU_METADATA_KEY",
    "OPERATION_DERIVED",
    "OPERATION_SIMULATED",
    "OPERATION_FABRICATED",
    "SOURCE_ORDER",
    "ClassInterval",
    "DEFAULT_CLASS_INTERVALS",
    "PerRecordValuation",
    "ValuationCase",
    "ValuationPolicyReport",
    "MultiSeedValuationReport",
    "add_valued_record",
    "compare_valuation_policies",
    "compare_valuation_policies_multiseed",
    "evaluate_valuation_policy",
    "make_per_record_valuation_fixture",
    "provenance_closure",
    "run_valuation_multiseed",
    "source_class_for_score",
    "trust_rank",
    "validate_interval_policy",
]
