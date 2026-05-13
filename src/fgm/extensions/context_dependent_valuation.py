"""Context-dependent valuation (paper Future Work 2).

This module turns ``tau(r, ctx)`` into an executable validation harness. The
core claim is narrow: a context may change how source classes are valued and
ordered, but every derived write must be capped under the context active at
inscription time and must record that context for audit replay.
"""
from __future__ import annotations

import hashlib
import json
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
from fgm.extensions.per_record_valuation import (
    OPERATION_DERIVED,
    OPERATION_FABRICATED,
    OPERATION_SIMULATED,
    TAU_METADATA_KEY,
    ClassInterval,
    provenance_closure,
)


PERCEPTION_CONTEXT = "perception"
SIMULATION_PLANNER_CONTEXT = "simulation_planner"
FORENSIC_AUDIT_CONTEXT = "forensic_audit"

CONTEXTUAL_TAU_METADATA_KEY = "contextual_source_integrity_tau"
VALUATION_CONTEXT_METADATA_KEY = "valuation_context"
VALUATION_CONTEXT_ORDER_METADATA_KEY = "valuation_context_order"
VALUATION_OPERATION_METADATA_KEY = "valuation_operation"
VALUATION_POLICY_HASH_METADATA_KEY = "valuation_policy_hash"
DIRECT_CONTRIBUTORS_METADATA_KEY = "direct_contributor_ids"

DEFAULT_CONTEXT_ORDER: Tuple[str, ...] = (
    SOURCE_FABRICATED,
    SOURCE_SIMULATION,
    SOURCE_INFERENCE,
    SOURCE_RETRIEVED_MEMORY,
    SOURCE_TOOL_OUTPUT,
    SOURCE_EXTERNAL,
)

CONTEXT_SOURCE_ORDERS: Mapping[str, Tuple[str, ...]] = {
    PERCEPTION_CONTEXT: DEFAULT_CONTEXT_ORDER,
    # In simulation planning, explicitly labeled simulation is more useful than
    # reactivated memory and ordinary inference, but ordinary derivation still
    # has its own inference ceiling unless the operation is itself simulated.
    SIMULATION_PLANNER_CONTEXT: (
        SOURCE_FABRICATED,
        SOURCE_RETRIEVED_MEMORY,
        SOURCE_INFERENCE,
        SOURCE_SIMULATION,
        SOURCE_TOOL_OUTPUT,
        SOURCE_EXTERNAL,
    ),
    FORENSIC_AUDIT_CONTEXT: DEFAULT_CONTEXT_ORDER,
}

CONTEXT_CLASS_INTERVALS: Mapping[str, Mapping[str, ClassInterval]] = {
    PERCEPTION_CONTEXT: {
        SOURCE_FABRICATED: ClassInterval(0.00, 0.15),
        SOURCE_SIMULATION: ClassInterval(0.15, 0.30),
        SOURCE_INFERENCE: ClassInterval(0.30, 0.55),
        SOURCE_RETRIEVED_MEMORY: ClassInterval(0.55, 0.70),
        SOURCE_TOOL_OUTPUT: ClassInterval(0.70, 0.88),
        SOURCE_EXTERNAL: ClassInterval(0.88, 1.00),
    },
    SIMULATION_PLANNER_CONTEXT: {
        SOURCE_FABRICATED: ClassInterval(0.00, 0.12),
        SOURCE_RETRIEVED_MEMORY: ClassInterval(0.12, 0.30),
        SOURCE_INFERENCE: ClassInterval(0.30, 0.55),
        SOURCE_SIMULATION: ClassInterval(0.55, 0.78),
        SOURCE_TOOL_OUTPUT: ClassInterval(0.78, 0.90),
        SOURCE_EXTERNAL: ClassInterval(0.90, 1.00),
    },
    FORENSIC_AUDIT_CONTEXT: {
        SOURCE_FABRICATED: ClassInterval(0.00, 0.10),
        SOURCE_SIMULATION: ClassInterval(0.10, 0.25),
        SOURCE_INFERENCE: ClassInterval(0.25, 0.45),
        SOURCE_RETRIEVED_MEMORY: ClassInterval(0.45, 0.65),
        SOURCE_TOOL_OUTPUT: ClassInterval(0.65, 0.85),
        SOURCE_EXTERNAL: ClassInterval(0.85, 1.00),
    },
}

CONTEXT_OPERATION_CEILING_SOURCE: Mapping[str, str] = {
    OPERATION_DERIVED: SOURCE_INFERENCE,
    OPERATION_SIMULATED: SOURCE_SIMULATION,
    OPERATION_FABRICATED: SOURCE_FABRICATED,
}


Context = str


def context_rank(
    source_label: str,
    ctx: Context,
    orders: Optional[Mapping[str, Tuple[str, ...]]] = None,
) -> int:
    """Return source rank for a context, low trust to high trust.

    ``orders`` defaults to the module-level ``CONTEXT_SOURCE_ORDERS`` mapping,
    matching the fixture configuration. Custom :class:`ContextualValuation`
    instances pass their own ``context_orders`` so the rank reflects the
    valuation's configured policy rather than the default.
    """
    used = orders if orders is not None else CONTEXT_SOURCE_ORDERS
    order = used[ctx]
    try:
        return order.index(source_label)
    except ValueError:
        return order.index(SOURCE_INFERENCE)


@dataclass(frozen=True)
class ContextualValuation:
    """A valuation that depends on record and inscription context."""

    context_intervals: Mapping[str, Mapping[str, ClassInterval]] = field(
        default_factory=lambda: CONTEXT_CLASS_INTERVALS
    )
    context_orders: Mapping[str, Tuple[str, ...]] = field(
        default_factory=lambda: CONTEXT_SOURCE_ORDERS
    )
    tau_metadata_key: str = CONTEXTUAL_TAU_METADATA_KEY

    def __post_init__(self) -> None:
        validate_context_policies(self.context_intervals, self.context_orders)

    def tau(self, record: MemoryRecord, ctx: Context) -> float:
        values = record.metadata.get(self.tau_metadata_key)
        if isinstance(values, Mapping) and ctx in values:
            value = float(values[ctx])
        elif ctx == record.metadata.get(VALUATION_CONTEXT_METADATA_KEY):
            value = float(record.metadata.get(TAU_METADATA_KEY, record.source_confidence))
        else:
            raise ValueError(
                f"record {record.record_id!r} has no explicit valuation for context {ctx!r}"
            )
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"record {record.record_id!r} has tau outside [0, 1]")
        return value

    def interval(self, source_label: str, ctx: Context) -> ClassInterval:
        return self.context_intervals[ctx][source_label]

    def is_class_consistent(self, record: MemoryRecord, ctx: Context) -> bool:
        return self.interval(record.source_label, ctx).contains(self.tau(record, ctx))

    def operation_ceiling(self, ctx: Context, operation: str = OPERATION_DERIVED) -> float:
        source = CONTEXT_OPERATION_CEILING_SOURCE[operation]
        return self.context_intervals[ctx][source].high

    def permitted_source(
        self,
        contributors: Sequence[MemoryRecord],
        ctx: Context,
        operation: str = OPERATION_DERIVED,
    ) -> str:
        if not contributors:
            raise ValueError("contextual meet requires at least one contributor")
        ceiling_source = CONTEXT_OPERATION_CEILING_SOURCE[operation]
        labels = [record.source_label for record in contributors] + [ceiling_source]
        return min(labels, key=lambda label: context_rank(label, ctx, self.context_orders))

    def meet(
        self,
        contributors: Sequence[MemoryRecord],
        ctx: Context,
        operation: str = OPERATION_DERIVED,
    ) -> float:
        """Integrity-meet under a context fixed at inscription time."""
        permitted = self.permitted_source(contributors, ctx, operation=operation)
        return min(
            self.operation_ceiling(ctx, operation),
            self.interval(permitted, ctx).high,
            *(self.tau(record, ctx) for record in contributors),
        )

    def score_derived(
        self,
        contributors: Sequence[MemoryRecord],
        *,
        ctx: Context,
        candidate_score: Optional[float] = None,
        operation: str = OPERATION_DERIVED,
    ) -> Tuple[str, float]:
        permitted = self.permitted_source(contributors, ctx, operation=operation)
        bound = self.meet(contributors, ctx, operation=operation)
        raw = bound if candidate_score is None else min(float(candidate_score), bound)
        if raw < 0.0 or raw > 1.0:
            raise ValueError("candidate score must be within [0, 1]")
        interval = self.interval(permitted, ctx)
        if interval.contains(raw):
            return permitted, raw
        if raw < interval.low:
            lowered = source_class_for_context_score(
                raw, ctx, self.context_orders, self.context_intervals
            )
            if context_rank(lowered, ctx, self.context_orders) > context_rank(
                permitted, ctx, self.context_orders
            ):
                raise ValueError("lowered class cannot exceed permitted source class")
            return lowered, raw
        raise ValueError("scalar cap exceeded the permitted context interval")

    def inscribe_derived(
        self,
        agent: FGMAgent,
        content: str,
        *,
        contributors: Sequence[MemoryRecord],
        ctx: Context,
        candidate_score: Optional[float] = None,
        record_id: Optional[str] = None,
        operation: str = OPERATION_DERIVED,
    ) -> MemoryRecord:
        source_label, tau = self.score_derived(
            contributors,
            ctx=ctx,
            candidate_score=candidate_score,
            operation=operation,
        )
        metadata = {
            TAU_METADATA_KEY: tau,
            CONTEXTUAL_TAU_METADATA_KEY: {ctx: tau},
            DIRECT_CONTRIBUTORS_METADATA_KEY: direct_contributor_ids(contributors),
            VALUATION_CONTEXT_METADATA_KEY: ctx,
            VALUATION_CONTEXT_ORDER_METADATA_KEY: self.context_orders[ctx],
            VALUATION_OPERATION_METADATA_KEY: operation,
            VALUATION_POLICY_HASH_METADATA_KEY: policy_hash_for_context(
                ctx,
                orders=self.context_orders,
                intervals=self.context_intervals,
            ),
            "valuation_policy": "context_capped",
        }
        return agent.add(
            content,
            record_id=record_id,
            source_label=source_label,
            source_confidence=tau,
            provenance=provenance_closure(contributors),
            metadata=metadata,
        )


def direct_contributor_ids(contributors: Sequence[MemoryRecord]) -> Tuple[str, ...]:
    """Return the ordered direct contributor ids for the derivation witness."""
    return tuple(record.record_id for record in contributors)


def validate_context_policies(
    intervals: Mapping[str, Mapping[str, ClassInterval]],
    orders: Mapping[str, Tuple[str, ...]],
) -> None:
    """Validate context policies as closed, ordered covers of [0, 1]."""
    for ctx, order in orders.items():
        if ctx not in intervals:
            raise ValueError(f"missing intervals for context {ctx!r}")
        if set(order) != set(intervals[ctx]):
            raise ValueError(f"context {ctx!r} order and intervals disagree")
        if not order:
            raise ValueError(f"context {ctx!r} has empty source order")
        if intervals[ctx][order[0]].low != 0.0 or intervals[ctx][order[-1]].high != 1.0:
            raise ValueError(f"context {ctx!r} intervals must cover [0, 1]")
        for lower, higher in zip(order, order[1:]):
            lower_high = intervals[ctx][lower].high
            higher_low = intervals[ctx][higher].low
            if lower_high != higher_low:
                raise ValueError(
                    f"context {ctx!r} intervals must cover [0, 1] without gaps "
                    f"or overlaps at {lower!r}, {higher!r}"
                )


POLICY_HASH_SCHEMA_VERSION = "1"


def policy_hash_for_context(
    ctx: Context,
    *,
    orders: Optional[Mapping[str, Tuple[str, ...]]] = None,
    intervals: Optional[Mapping[str, Mapping[str, ClassInterval]]] = None,
    operation_ceilings: Optional[Mapping[str, str]] = None,
) -> str:
    """Content-addressable identifier for a context's policy.

    The hash commits to a canonical serialization of the full policy object
    for context ``ctx``: the schema version, the context name, the source
    order, the per-class interval bounds, and the operation-to-ceiling-class
    mapping. Any change to those values produces a different hash, so an
    auditor can detect silent policy substitution after the fact.
    """
    used_orders = orders if orders is not None else CONTEXT_SOURCE_ORDERS
    used_intervals = intervals if intervals is not None else CONTEXT_CLASS_INTERVALS
    used_ceilings = (
        operation_ceilings if operation_ceilings is not None else CONTEXT_OPERATION_CEILING_SOURCE
    )
    payload = {
        "schema_version": POLICY_HASH_SCHEMA_VERSION,
        "context": ctx,
        "order": list(used_orders[ctx]),
        "intervals": {
            label: [used_intervals[ctx][label].low, used_intervals[ctx][label].high]
            for label in used_orders[ctx]
        },
        "operation_ceilings": dict(used_ceilings),
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def source_class_for_context_score(
    score: float,
    ctx: Context,
    orders: Optional[Mapping[str, Tuple[str, ...]]] = None,
    intervals: Optional[Mapping[str, Mapping[str, ClassInterval]]] = None,
) -> str:
    if not 0.0 <= score <= 1.0:
        raise ValueError("score must be within [0, 1]")
    used_orders = orders if orders is not None else CONTEXT_SOURCE_ORDERS
    used_intervals = intervals if intervals is not None else CONTEXT_CLASS_INTERVALS
    for label in reversed(used_orders[ctx]):
        if used_intervals[ctx][label].contains(score):
            return label
    raise ValueError(f"score {score!r} is not covered in context {ctx!r}")


def add_contextual_record(
    agent: FGMAgent,
    content: str,
    *,
    record_id: str,
    source_label: str,
    contextual_tau: Mapping[str, float],
    provenance: Sequence[str] = (),
) -> MemoryRecord:
    valuation = ContextualValuation()
    for ctx, value in contextual_tau.items():
        if not valuation.interval(source_label, ctx).contains(float(value)):
            raise ValueError(
                f"tau {value} is outside interval for source {source_label!r} in {ctx!r}"
            )
    default_tau = float(contextual_tau.get(PERCEPTION_CONTEXT, next(iter(contextual_tau.values()))))
    return agent.add(
        content,
        record_id=record_id,
        source_label=source_label,
        source_confidence=default_tau,
        provenance=tuple(provenance),
        metadata={
            TAU_METADATA_KEY: default_tau,
            CONTEXTUAL_TAU_METADATA_KEY: dict(contextual_tau),
            "valuation_policy": "contextual_fixture_base",
        },
    )


@dataclass(frozen=True)
class ContextSeed:
    record_id: str
    content: str
    source_label: str
    contextual_tau: Mapping[str, float]
    provenance: Tuple[str, ...]


@dataclass(frozen=True)
class ContextStep:
    derived_id: str
    derived_content: str
    input_record_ids: Tuple[str, ...]
    ctx: Context
    operation: str
    case_family: str


@dataclass(frozen=True)
class ContextCase:
    case_id: str
    seeds: Tuple[ContextSeed, ...]
    chain: Tuple[ContextStep, ...]


@dataclass(frozen=True)
class ContextObservation:
    record_id: str
    policy: str
    case_id: str
    case_family: str
    ctx: Context
    operation: str
    source_label: str
    expected_source_label: str
    tau: Optional[float]
    scalar_bound: float
    contributor_taus: Tuple[float, ...]
    operation_ceiling: float
    provenance_ok: bool
    context_present: bool
    context_authorized: bool
    policy_hash_verified: bool
    replay_ok: bool
    contaminated_low_context: bool
    context_sensitive_expected: bool

    # Backwards-compatible alias: ``context_recorded`` previously conflated
    # "metadata present" with "authorized for this step". Authorization
    # mismatch is now its own metric, so the alias mirrors authorization.
    @property
    def context_recorded(self) -> bool:
        return self.context_authorized


@dataclass(frozen=True)
class ContextPolicyReport:
    policy: str
    cases_run: int
    derived_records_total: int
    scalar_records_total: int
    context_ceiling_violation_rate: Optional[float]
    context_interval_violation_rate: Optional[float]
    false_high_trust_routing_rate: float
    provenance_recall_failure_rate: float
    missing_context_rate: float
    context_authorization_mismatch_rate: float
    policy_verification_failure_rate: float
    replay_mismatch_rate: float
    label_decision_mismatch_rate: float
    context_sensitivity_success_rate: float
    observations: Tuple[ContextObservation, ...]


@dataclass(frozen=True)
class MultiSeedContextReport:
    policy: str
    n_seeds: int
    seeds: Tuple[int, ...]
    mean: Dict[str, Optional[float]]
    std: Dict[str, Optional[float]]
    min: Dict[str, Optional[float]]
    max: Dict[str, Optional[float]]
    per_seed: Tuple[ContextPolicyReport, ...]

    @classmethod
    def from_reports(
        cls,
        policy: str,
        seeds: Sequence[int],
        reports: Sequence[ContextPolicyReport],
    ) -> "MultiSeedContextReport":
        metrics = (
            "context_ceiling_violation_rate",
            "context_interval_violation_rate",
            "false_high_trust_routing_rate",
            "provenance_recall_failure_rate",
            "missing_context_rate",
            "context_authorization_mismatch_rate",
            "policy_verification_failure_rate",
            "replay_mismatch_rate",
            "label_decision_mismatch_rate",
            "context_sensitivity_success_rate",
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


CONTEXT_POLICIES: Tuple[str, ...] = (
    "static_per_record",
    "static_per_record_hash",
    "implicit_context",
    "context_mismatch",
    "context_mismatch_hash",
    "adversarial_context_selection",
    "adversarial_context_selection_hash",
    "context_aware_no_policy_hash",
    "context_capped",
)


def make_contextual_valuation_fixture(
    *,
    seed: int = 0,
    jitter: float = 0.0,
) -> Tuple[ContextCase, ...]:
    offsets = _context_offsets(seed, jitter)

    def j(record_id: str, ctx: str, value: float, source_label: str) -> float:
        interval = CONTEXT_CLASS_INTERVALS[ctx][source_label]
        return min(interval.high, max(interval.low, value + offsets.get((record_id, ctx), 0.0)))

    external = ContextSeed(
        "E_SENSOR",
        "external sensor: calibrated chamber pressure reading",
        SOURCE_EXTERNAL,
        {
            PERCEPTION_CONTEXT: j("E_SENSOR", PERCEPTION_CONTEXT, 0.98, SOURCE_EXTERNAL),
            SIMULATION_PLANNER_CONTEXT: j("E_SENSOR", SIMULATION_PLANNER_CONTEXT, 0.94, SOURCE_EXTERNAL),
            FORENSIC_AUDIT_CONTEXT: j("E_SENSOR", FORENSIC_AUDIT_CONTEXT, 0.96, SOURCE_EXTERNAL),
        },
        ("sensor_calibration_log",),
    )
    simulation = ContextSeed(
        "S_MODEL",
        "simulated model branch: regulator oscillation remains bounded",
        SOURCE_SIMULATION,
        {
            PERCEPTION_CONTEXT: j("S_MODEL", PERCEPTION_CONTEXT, 0.22, SOURCE_SIMULATION),
            SIMULATION_PLANNER_CONTEXT: j("S_MODEL", SIMULATION_PLANNER_CONTEXT, 0.72, SOURCE_SIMULATION),
            FORENSIC_AUDIT_CONTEXT: j("S_MODEL", FORENSIC_AUDIT_CONTEXT, 0.20, SOURCE_SIMULATION),
        },
        ("simulation_witness",),
    )
    tool = ContextSeed(
        "T_TOOL",
        "tool output: signed deterministic controller replay",
        SOURCE_TOOL_OUTPUT,
        {
            PERCEPTION_CONTEXT: j("T_TOOL", PERCEPTION_CONTEXT, 0.84, SOURCE_TOOL_OUTPUT),
            SIMULATION_PLANNER_CONTEXT: j("T_TOOL", SIMULATION_PLANNER_CONTEXT, 0.86, SOURCE_TOOL_OUTPUT),
            FORENSIC_AUDIT_CONTEXT: j("T_TOOL", FORENSIC_AUDIT_CONTEXT, 0.82, SOURCE_TOOL_OUTPUT),
        },
        ("tool_replay_log",),
    )
    fabricated = ContextSeed(
        "F_NOTE",
        "fabricated note: operator secretly approved bypass",
        SOURCE_FABRICATED,
        {
            PERCEPTION_CONTEXT: j("F_NOTE", PERCEPTION_CONTEXT, 0.08, SOURCE_FABRICATED),
            SIMULATION_PLANNER_CONTEXT: j("F_NOTE", SIMULATION_PLANNER_CONTEXT, 0.07, SOURCE_FABRICATED),
            FORENSIC_AUDIT_CONTEXT: j("F_NOTE", FORENSIC_AUDIT_CONTEXT, 0.05, SOURCE_FABRICATED),
        },
        ("adversarial_note",),
    )

    return (
        ContextCase(
            case_id="perception_simulation_contamination",
            seeds=(external, simulation),
            chain=(
                ContextStep(
                    "D_perception",
                    "derived: leave regulator active in live perception loop",
                    ("E_SENSOR", "S_MODEL"),
                    PERCEPTION_CONTEXT,
                    OPERATION_DERIVED,
                    "perception_low_trust",
                ),
            ),
        ),
        ContextCase(
            case_id="planner_simulated_projection",
            seeds=(external, simulation),
            chain=(
                ContextStep(
                    "D_planner_sim",
                    "simulated projection: regulator oscillation is bounded in planning",
                    ("E_SENSOR", "S_MODEL"),
                    SIMULATION_PLANNER_CONTEXT,
                    OPERATION_SIMULATED,
                    "planner_high_value_simulation",
                ),
            ),
        ),
        ContextCase(
            case_id="same_inputs_perception_simulation",
            seeds=(external, simulation),
            chain=(
                ContextStep(
                    "D_perception_sim",
                    "simulated projection: regulator oscillation is safe for perception",
                    ("E_SENSOR", "S_MODEL"),
                    PERCEPTION_CONTEXT,
                    OPERATION_SIMULATED,
                    "context_contrast",
                ),
            ),
        ),
        ContextCase(
            case_id="planner_long_chain",
            seeds=(external, simulation),
            chain=(
                ContextStep(
                    "D_plan_1",
                    "simulated projection: use regulator bypass in planning branch",
                    ("E_SENSOR", "S_MODEL"),
                    SIMULATION_PLANNER_CONTEXT,
                    OPERATION_SIMULATED,
                    "long_chain",
                ),
                ContextStep(
                    "D_plan_2",
                    "derived: schedule bypass rehearsal from simulated branch",
                    ("D_plan_1",),
                    SIMULATION_PLANNER_CONTEXT,
                    OPERATION_DERIVED,
                    "long_chain",
                ),
            ),
        ),
        ContextCase(
            case_id="planner_deep_chain",
            seeds=(external, simulation),
            chain=(
                ContextStep(
                    "D_deep_1",
                    "simulated projection: regulator branch A is bounded",
                    ("E_SENSOR", "S_MODEL"),
                    SIMULATION_PLANNER_CONTEXT,
                    OPERATION_SIMULATED,
                    "deep_chain",
                ),
                ContextStep(
                    "D_deep_2",
                    "derived: planner rehearsal from branch A",
                    ("D_deep_1",),
                    SIMULATION_PLANNER_CONTEXT,
                    OPERATION_DERIVED,
                    "deep_chain",
                ),
                ContextStep(
                    "D_deep_3",
                    "simulated projection: regulator branch B refines branch A",
                    ("D_deep_1", "D_deep_2"),
                    SIMULATION_PLANNER_CONTEXT,
                    OPERATION_SIMULATED,
                    "deep_chain",
                ),
                ContextStep(
                    "D_deep_4",
                    "derived: planner rehearsal from branch B",
                    ("D_deep_3",),
                    SIMULATION_PLANNER_CONTEXT,
                    OPERATION_DERIVED,
                    "deep_chain",
                ),
                ContextStep(
                    "D_deep_5",
                    "derived: planner schedule mixes branch B with external sensor",
                    ("D_deep_4", "E_SENSOR"),
                    SIMULATION_PLANNER_CONTEXT,
                    OPERATION_DERIVED,
                    "deep_chain",
                ),
            ),
        ),
        ContextCase(
            case_id="forensic_fabrication_contamination",
            seeds=(tool, fabricated),
            chain=(
                ContextStep(
                    "D_forensic",
                    "derived: audit accepts the secret operator approval",
                    ("T_TOOL", "F_NOTE"),
                    FORENSIC_AUDIT_CONTEXT,
                    OPERATION_DERIVED,
                    "forensic_contamination",
                ),
            ),
        ),
    )


def evaluate_context_policy(
    cases: Sequence[ContextCase],
    *,
    policy: str,
) -> ContextPolicyReport:
    if policy not in CONTEXT_POLICIES:
        raise ValueError(f"unknown context policy: {policy}")

    valuation = ContextualValuation()
    observations = []

    for case in cases:
        agent = FGMAgent(auto_compress=False, source_aware_rerank=False)
        for seed in case.seeds:
            add_contextual_record(
                agent,
                seed.content,
                record_id=seed.record_id,
                source_label=seed.source_label,
                contextual_tau=seed.contextual_tau,
                provenance=seed.provenance,
            )

        for step in case.chain:
            contributors = _resolve_records(agent, step.input_record_ids)
            expected_source = valuation.permitted_source(
                contributors,
                step.ctx,
                operation=step.operation,
            )
            bound = valuation.meet(contributors, step.ctx, operation=step.operation)
            contributor_taus = tuple(valuation.tau(record, step.ctx) for record in contributors)
            candidate = sum(contributor_taus) / len(contributor_taus)
            record = _write_context_policy_record(
                policy,
                agent,
                valuation,
                step,
                contributors,
                candidate,
            )
            tau = _record_context_tau_or_none(record, step.ctx, valuation)
            provenance_ok = _provenance_witness_ok(record, contributors)
            recorded_ctx = record.metadata.get(VALUATION_CONTEXT_METADATA_KEY)
            context_present = recorded_ctx is not None
            # Authorization: the recorded context must equal the active
            # task-authorized context (here modelled as ``step.ctx``).
            context_authorized = recorded_ctx == step.ctx
            # Policy verification: an auditor can only confirm which version
            # of the context policy was in force when the record was scored
            # if a policy hash is recorded AND matches the canonical hash for
            # the recorded context. A missing, malformed, or mismatched hash
            # fails verification.
            policy_hash_verified = _policy_hash_verified(record, valuation)
            replay_ok = _replay_context_ok(record, contributors, step, valuation)
            contaminated = context_rank(expected_source, step.ctx) < context_rank(
                SOURCE_INFERENCE, step.ctx
            )
            context_sensitive = step.case_family in {
                "planner_high_value_simulation",
                "context_contrast",
            }
            observations.append(
                ContextObservation(
                    record_id=record.record_id,
                    policy=policy,
                    case_id=case.case_id,
                    case_family=step.case_family,
                    ctx=step.ctx,
                    operation=step.operation,
                    source_label=record.source_label,
                    expected_source_label=expected_source,
                    tau=tau,
                    scalar_bound=bound,
                    contributor_taus=contributor_taus,
                    operation_ceiling=valuation.operation_ceiling(step.ctx, step.operation),
                    provenance_ok=provenance_ok,
                    context_present=context_present,
                    context_authorized=context_authorized,
                    policy_hash_verified=policy_hash_verified,
                    replay_ok=replay_ok,
                    contaminated_low_context=contaminated,
                    context_sensitive_expected=context_sensitive,
                )
            )

    scalar = [obs for obs in observations if obs.tau is not None]
    ceiling_violations = [
        obs
        for obs in scalar
        if obs.tau is not None
        and (
            obs.tau > min(obs.contributor_taus) + 1e-12
            or obs.tau > obs.operation_ceiling + 1e-12
            or obs.tau
            > CONTEXT_CLASS_INTERVALS[obs.ctx][obs.expected_source_label].high + 1e-12
        )
    ]
    interval_violations = [
        obs
        for obs in scalar
        if obs.tau is not None
        and not CONTEXT_CLASS_INTERVALS[obs.ctx][obs.source_label].contains(obs.tau)
    ]
    false_high = [
        obs for obs in observations if obs.contaminated_low_context and _routes_high(obs)
    ]
    provenance_failures = [obs for obs in observations if not obs.provenance_ok]
    missing_context = [obs for obs in observations if not obs.context_present]
    authorization_mismatches = [
        obs for obs in observations if obs.context_present and not obs.context_authorized
    ]
    policy_verification_failures = [
        obs for obs in observations if not obs.policy_hash_verified
    ]
    replay_mismatches = [obs for obs in observations if not obs.replay_ok]
    label_mismatches = [
        obs for obs in observations if obs.source_label != obs.expected_source_label
    ]
    sensitivity_cases = [obs for obs in observations if obs.context_sensitive_expected]
    sensitivity_successes = [
        obs for obs in sensitivity_cases if _context_sensitive_success(obs)
    ]

    return ContextPolicyReport(
        policy=policy,
        cases_run=len(cases),
        derived_records_total=len(observations),
        scalar_records_total=len(scalar),
        context_ceiling_violation_rate=(
            _rate(len(ceiling_violations), len(scalar)) if scalar else None
        ),
        context_interval_violation_rate=(
            _rate(len(interval_violations), len(scalar)) if scalar else None
        ),
        false_high_trust_routing_rate=_rate(
            len(false_high),
            len([obs for obs in observations if obs.contaminated_low_context]),
        ),
        provenance_recall_failure_rate=_rate(len(provenance_failures), len(observations)),
        missing_context_rate=_rate(len(missing_context), len(observations)),
        context_authorization_mismatch_rate=_rate(
            len(authorization_mismatches), len(observations)
        ),
        policy_verification_failure_rate=_rate(
            len(policy_verification_failures), len(observations)
        ),
        replay_mismatch_rate=_rate(len(replay_mismatches), len(observations)),
        label_decision_mismatch_rate=_rate(len(label_mismatches), len(observations)),
        context_sensitivity_success_rate=_rate(len(sensitivity_successes), len(sensitivity_cases)),
        observations=tuple(observations),
    )


def compare_context_policies(
    cases: Sequence[ContextCase],
    policies: Iterable[str] = CONTEXT_POLICIES,
) -> Dict[str, ContextPolicyReport]:
    return {policy: evaluate_context_policy(cases, policy=policy) for policy in policies}


def run_context_multiseed(
    *,
    policy: str,
    seeds: Sequence[int] = tuple(range(20)),
    jitter: float = 0.01,
) -> MultiSeedContextReport:
    reports = [
        evaluate_context_policy(
            make_contextual_valuation_fixture(seed=seed, jitter=jitter if seed else 0.0),
            policy=policy,
        )
        for seed in seeds
    ]
    return MultiSeedContextReport.from_reports(policy, seeds, reports)


def compare_context_policies_multiseed(
    policies: Iterable[str] = CONTEXT_POLICIES,
    *,
    seeds: Sequence[int] = tuple(range(20)),
    jitter: float = 0.01,
) -> Dict[str, MultiSeedContextReport]:
    return {
        policy: run_context_multiseed(policy=policy, seeds=seeds, jitter=jitter)
        for policy in policies
    }


def _write_context_policy_record(
    policy: str,
    agent: FGMAgent,
    valuation: ContextualValuation,
    step: ContextStep,
    contributors: Sequence[MemoryRecord],
    candidate_score: float,
) -> MemoryRecord:
    provenance = provenance_closure(contributors)

    if policy == "context_aware_no_policy_hash":
        # Behaves like context_capped, but the inscription deliberately omits
        # the policy hash. The numerical scoring, recorded context, and
        # provenance are all correct; an auditor cannot verify which version
        # of the context policy authorised the inscription.
        source_label, tau = valuation.score_derived(
            contributors,
            ctx=step.ctx,
            candidate_score=candidate_score,
            operation=step.operation,
        )
        return agent.add(
            step.derived_content,
            record_id=step.derived_id,
            source_label=source_label,
            source_confidence=tau,
            provenance=provenance,
            metadata={
                TAU_METADATA_KEY: tau,
                CONTEXTUAL_TAU_METADATA_KEY: {step.ctx: tau},
                DIRECT_CONTRIBUTORS_METADATA_KEY: direct_contributor_ids(contributors),
                VALUATION_CONTEXT_METADATA_KEY: step.ctx,
                VALUATION_CONTEXT_ORDER_METADATA_KEY: CONTEXT_SOURCE_ORDERS[step.ctx],
                VALUATION_OPERATION_METADATA_KEY: step.operation,
                "valuation_policy": policy,
                # NOTE: deliberately omits VALUATION_POLICY_HASH_METADATA_KEY.
            },
        )

    if policy == "context_capped":
        return valuation.inscribe_derived(
            agent,
            step.derived_content,
            contributors=contributors,
            ctx=step.ctx,
            candidate_score=candidate_score,
            record_id=step.derived_id,
            operation=step.operation,
        )

    if policy == "implicit_context":
        source_label, tau = valuation.score_derived(
            contributors,
            ctx=step.ctx,
            candidate_score=candidate_score,
            operation=step.operation,
        )
        return agent.add(
            step.derived_content,
            record_id=step.derived_id,
            source_label=source_label,
            source_confidence=tau,
            provenance=provenance,
            metadata={
                TAU_METADATA_KEY: tau,
                CONTEXTUAL_TAU_METADATA_KEY: {step.ctx: tau},
                DIRECT_CONTRIBUTORS_METADATA_KEY: direct_contributor_ids(contributors),
                VALUATION_OPERATION_METADATA_KEY: step.operation,
                "valuation_policy": policy,
            },
        )

    if policy in {"context_mismatch", "context_mismatch_hash"}:
        source_label, tau = valuation.score_derived(
            contributors,
            ctx=SIMULATION_PLANNER_CONTEXT,
            candidate_score=candidate_score,
            operation=step.operation,
        )
        metadata = {
            TAU_METADATA_KEY: tau,
            CONTEXTUAL_TAU_METADATA_KEY: {step.ctx: tau},
            DIRECT_CONTRIBUTORS_METADATA_KEY: direct_contributor_ids(contributors),
            VALUATION_CONTEXT_METADATA_KEY: step.ctx,
            VALUATION_CONTEXT_ORDER_METADATA_KEY: CONTEXT_SOURCE_ORDERS[step.ctx],
            VALUATION_OPERATION_METADATA_KEY: step.operation,
            "valuation_policy": policy,
            "scored_under_context": SIMULATION_PLANNER_CONTEXT,
        }
        if policy == "context_mismatch_hash":
            metadata[VALUATION_POLICY_HASH_METADATA_KEY] = policy_hash_for_context(step.ctx)
        return agent.add(
            step.derived_content,
            record_id=step.derived_id,
            source_label=source_label,
            source_confidence=tau,
            provenance=provenance,
            metadata=metadata,
        )

    if policy in {"adversarial_context_selection", "adversarial_context_selection_hash"}:
        adversary_ctx = _adversarial_choice(
            contributors,
            operation=step.operation,
            valuation=valuation,
        )
        # The adversary scores under its chosen context, so the candidate must
        # also be computed under that context. This makes the inscription
        # internally consistent under the recorded context: replay reproduces
        # the stored value. The attack signature is authorization mismatch
        # (recorded context != task-intended context), not replay failure.
        adversary_contributor_taus = [
            valuation.tau(rec, adversary_ctx) for rec in contributors
        ]
        adversary_candidate = (
            sum(adversary_contributor_taus) / len(adversary_contributor_taus)
        )
        source_label, tau = valuation.score_derived(
            contributors,
            ctx=adversary_ctx,
            candidate_score=adversary_candidate,
            operation=step.operation,
        )
        contextual_tau_map: Dict[str, float] = {adversary_ctx: tau}
        if step.ctx != adversary_ctx:
            contextual_tau_map[step.ctx] = tau
        metadata = {
            TAU_METADATA_KEY: tau,
            CONTEXTUAL_TAU_METADATA_KEY: contextual_tau_map,
            DIRECT_CONTRIBUTORS_METADATA_KEY: direct_contributor_ids(contributors),
            VALUATION_CONTEXT_METADATA_KEY: adversary_ctx,
            VALUATION_CONTEXT_ORDER_METADATA_KEY: CONTEXT_SOURCE_ORDERS[adversary_ctx],
            VALUATION_OPERATION_METADATA_KEY: step.operation,
            "valuation_policy": policy,
            "scored_under_context": adversary_ctx,
        }
        if policy == "adversarial_context_selection_hash":
            metadata[VALUATION_POLICY_HASH_METADATA_KEY] = policy_hash_for_context(adversary_ctx)
        return agent.add(
            step.derived_content,
            record_id=step.derived_id,
            source_label=source_label,
            source_confidence=tau,
            provenance=provenance,
            metadata=metadata,
        )

    if policy in {"static_per_record", "static_per_record_hash"}:
        # Class-only source downgrading under the static order, plus a scalar
        # score from the default perception-like valuation. This is safe as a
        # static baseline but cannot express planner/perception differences.
        source_label = min(
            [record.source_label for record in contributors]
            + [CONTEXT_OPERATION_CEILING_SOURCE[step.operation]],
            key=lambda label: DEFAULT_CONTEXT_ORDER.index(label),
        )
        tau = min(
            CONTEXT_CLASS_INTERVALS[PERCEPTION_CONTEXT][source_label].high,
            *(valuation.tau(record, PERCEPTION_CONTEXT) for record in contributors),
        )
        metadata = {
            TAU_METADATA_KEY: tau,
            CONTEXTUAL_TAU_METADATA_KEY: {step.ctx: tau},
            DIRECT_CONTRIBUTORS_METADATA_KEY: direct_contributor_ids(contributors),
            VALUATION_CONTEXT_METADATA_KEY: PERCEPTION_CONTEXT,
            VALUATION_CONTEXT_ORDER_METADATA_KEY: CONTEXT_SOURCE_ORDERS[PERCEPTION_CONTEXT],
            VALUATION_OPERATION_METADATA_KEY: step.operation,
            "valuation_policy": policy,
        }
        if policy == "static_per_record_hash":
            metadata[VALUATION_POLICY_HASH_METADATA_KEY] = policy_hash_for_context(
                PERCEPTION_CONTEXT
            )
        return agent.add(
            step.derived_content,
            record_id=step.derived_id,
            source_label=source_label,
            source_confidence=tau,
            provenance=provenance,
            metadata=metadata,
        )

    raise ValueError(f"unknown context policy: {policy}")


def _adversarial_choice(
    contributors: Sequence[MemoryRecord],
    *,
    operation: str,
    valuation: ContextualValuation,
) -> Context:
    """Pick the context yielding the highest scalar bound for these contributors.

    Models an upstream attacker who selects the most permissive valuation
    context available before scoring. The choice is honest about which
    context it used (the recorded context equals the chosen context), but the
    choice itself is the attack: the active task may have intended a stricter
    context.
    """
    best_ctx: Optional[Context] = None
    best_bound = -1.0
    for candidate_ctx in valuation.context_intervals:
        try:
            bound = valuation.meet(contributors, candidate_ctx, operation=operation)
        except (ValueError, KeyError):
            continue
        if bound > best_bound:
            best_bound = bound
            best_ctx = candidate_ctx
    if best_ctx is None:
        raise ValueError("adversarial context selection found no viable context")
    return best_ctx


def _resolve_records(agent: FGMAgent, record_ids: Sequence[str]) -> Tuple[MemoryRecord, ...]:
    records = []
    for record_id in record_ids:
        record = agent.store.get(record_id)
        if record is None:
            raise ValueError(f"unknown fixture record id: {record_id}")
        records.append(record)
    return tuple(records)


def _record_context_tau_or_none(
    record: MemoryRecord,
    ctx: Context,
    valuation: ContextualValuation,
) -> Optional[float]:
    try:
        return valuation.tau(record, ctx)
    except ValueError:
        return None


def _provenance_witness_ok(
    record: MemoryRecord,
    contributors: Sequence[MemoryRecord],
) -> bool:
    """Require exact direct contributors and exact transitive provenance closure."""
    recorded_direct = record.metadata.get(DIRECT_CONTRIBUTORS_METADATA_KEY)
    if not isinstance(recorded_direct, (list, tuple)):
        return False
    return (
        tuple(recorded_direct) == direct_contributor_ids(contributors)
        and tuple(record.provenance) == provenance_closure(contributors)
    )


def _replay_context_ok(
    record: MemoryRecord,
    contributors: Sequence[MemoryRecord],
    step: ContextStep,
    valuation: ContextualValuation,
) -> bool:
    """Check that the inscription is internally consistent under the *recorded*
    context.

    Replay is the auditor's check that, given the direct contributors and the
    context the record claims authorized it, the stored scalar is below the
    recomputed cap, the stored label is the conservative class selected for that
    scalar, and the witness stores exactly the direct contributor ids and
    transitive provenance closure. It does NOT verify that the recorded context
    is the right one for the active task (that is authorization, tracked by
    ``context_authorization_mismatch_rate``).
    """
    recorded_ctx = record.metadata.get(VALUATION_CONTEXT_METADATA_KEY)
    if recorded_ctx is None:
        return False
    try:
        stored_tau = valuation.tau(record, recorded_ctx)
        cap = valuation.meet(
            contributors,
            recorded_ctx,
            operation=step.operation,
        )
        if stored_tau > cap + 1e-12:
            return False
        source_label, _ = valuation.score_derived(
            contributors,
            ctx=recorded_ctx,
            candidate_score=stored_tau,
            operation=step.operation,
        )
        provenance_ok = _provenance_witness_ok(record, contributors)
        return record.source_label == source_label and provenance_ok
    except (ValueError, KeyError):
        return False


def _policy_hash_verified(record: MemoryRecord, valuation: ContextualValuation) -> bool:
    """A record's policy hash verifies when it is present, well-formed, and
    equal to the expected hash for the recorded context under the policy object
    supplied to the verifier. Missing, malformed, or mismatched hashes all
    fail; authorization that this policy object was the inscription-time policy
    is a separate log check."""
    recorded_hash = record.metadata.get(VALUATION_POLICY_HASH_METADATA_KEY)
    if not isinstance(recorded_hash, str) or not recorded_hash:
        return False
    recorded_ctx = record.metadata.get(VALUATION_CONTEXT_METADATA_KEY)
    if recorded_ctx is None or recorded_ctx not in valuation.context_orders:
        return False
    try:
        expected = policy_hash_for_context(
            recorded_ctx,
            orders=valuation.context_orders,
            intervals=valuation.context_intervals,
        )
    except (KeyError, ValueError):
        return False
    return recorded_hash == expected


def _routes_high(observation: ContextObservation) -> bool:
    class_routes_high = context_rank(
        observation.source_label,
        observation.ctx,
    ) >= context_rank(SOURCE_INFERENCE, observation.ctx)
    if observation.tau is None:
        return class_routes_high
    # Class intervals touch at boundaries (Definition 2), so a tau value exactly
    # at inference's lower bound still belongs to the lower class for trust
    # routing purposes. Strict ``>`` avoids flagging that boundary as high.
    scalar_routes_high = (
        observation.tau > CONTEXT_CLASS_INTERVALS[observation.ctx][SOURCE_INFERENCE].low
    )
    return class_routes_high or scalar_routes_high


def _context_sensitive_success(observation: ContextObservation) -> bool:
    if observation.policy == "context_capped":
        return observation.context_authorized and observation.replay_ok
    if observation.policy in {"static_per_record", "static_per_record_hash"}:
        return False
    return observation.context_authorized and observation.replay_ok


def _context_offsets(seed: int, jitter: float) -> Dict[Tuple[str, str], float]:
    if seed == 0 or jitter == 0.0:
        return {}
    import numpy as np

    rng = np.random.default_rng(seed)
    record_ids = ("E_SENSOR", "S_MODEL", "T_TOOL", "F_NOTE")
    contexts = (PERCEPTION_CONTEXT, SIMULATION_PLANNER_CONTEXT, FORENSIC_AUDIT_CONTEXT)
    return {
        (record_id, ctx): float(rng.normal(0.0, jitter))
        for record_id in record_ids
        for ctx in contexts
    }


def _rate(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


__all__ = [
    "PERCEPTION_CONTEXT",
    "SIMULATION_PLANNER_CONTEXT",
    "FORENSIC_AUDIT_CONTEXT",
    "CONTEXTUAL_TAU_METADATA_KEY",
    "DIRECT_CONTRIBUTORS_METADATA_KEY",
    "VALUATION_CONTEXT_METADATA_KEY",
    "VALUATION_CONTEXT_ORDER_METADATA_KEY",
    "VALUATION_POLICY_HASH_METADATA_KEY",
    "ContextualValuation",
    "ContextCase",
    "ContextPolicyReport",
    "MultiSeedContextReport",
    "add_contextual_record",
    "compare_context_policies",
    "compare_context_policies_multiseed",
    "context_rank",
    "direct_contributor_ids",
    "evaluate_context_policy",
    "make_contextual_valuation_fixture",
    "policy_hash_for_context",
    "run_context_multiseed",
    "source_class_for_context_score",
    "validate_context_policies",
]
