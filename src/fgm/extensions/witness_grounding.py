"""Witness grounding (upstream research-note promotion).

This module turns the Witness Grounding research note
(``references/Witness_Grounding_future_work.md``) into an executable
conformance harness. It is upstream of the numbered source-downgrading
chain: it does not change the lattice or the meet, it adds a predicate
over a record's provenance closure.

What this module does:

* classifies a record as *grounded* iff its transitive provenance closure
  reaches a primary grounding witness -- a ``tool_output`` or ``external``
  leaf the agent did not author;
* reports a store-level *grounding ratio* and whether a store has an
  integrity *gradient* above the ``inference`` ceiling;
* enforces the credibility-laundering invariant: an upward credibility
  revision is admitted only when its evidence record is grounded;
* demonstrates, in one deterministic selection step, that an ungrounded
  store can only select on coherence.

What this module does not do:

* it does not relax the meet rule -- grounding is a closure property, not
  a new source class;
* it does not make a grounded record true -- grounding makes a record
  answerable to something outside the system, nothing more;
* it does not model multi-agent selection dynamics -- the selection step
  is a single deterministic step, not a convergence simulation.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

from fgm.core import (
    MemoryRecord,
    MemoryStore,
    SOURCE_EXTERNAL,
    SOURCE_FABRICATED,
    SOURCE_INFERENCE,
    SOURCE_RETRIEVED_MEMORY,
    SOURCE_SIMULATION,
    SOURCE_TOOL_OUTPUT,
)
from fgm.extensions.per_record_valuation import (
    SOURCE_ORDER,
    trust_rank,
)
from fgm.extensions.time_varying_credibility import (
    CredibilityAnnotation,
    CredibilityUpdate,
    revise,
)

SELF_AUTHORED_CLASSES = frozenset(
    {SOURCE_FABRICATED, SOURCE_SIMULATION, SOURCE_INFERENCE}
)
WITNESS_COUPLED_CLASSES = frozenset(
    {SOURCE_RETRIEVED_MEMORY, SOURCE_TOOL_OUTPUT, SOURCE_EXTERNAL}
)
GROUNDING_WITNESS_CLASSES = frozenset({SOURCE_TOOL_OUTPUT, SOURCE_EXTERNAL})

Store = Mapping[str, MemoryRecord]


def is_primary(record: MemoryRecord, store: Store) -> bool:
    """A record is primary when no provenance id resolves to a stored record."""
    return not any(pid in store for pid in record.provenance)


def is_grounding_witness(record: MemoryRecord, store: Store) -> bool:
    """A primary record of class ``tool_output`` or ``external``.

    A reactivation (``retrieved_memory``) is never itself a grounding
    witness; it is grounded transitively through what it reactivates.
    """
    return (
        record.source_label in GROUNDING_WITNESS_CLASSES
        and is_primary(record, store)
    )


def provenance_closure(record: MemoryRecord, store: Store) -> frozenset:
    """Transitive set of stored ancestor record ids (excluding ``record``)."""
    seen: set[str] = set()
    frontier: list[str] = [pid for pid in record.provenance if pid in store]
    while frontier:
        pid = frontier.pop()
        if pid in seen:
            continue
        seen.add(pid)
        ancestor = store[pid]
        frontier.extend(
            p for p in ancestor.provenance if p in store and p not in seen
        )
    return frozenset(seen)


def is_grounded(record: MemoryRecord, store: Store) -> bool:
    """True iff ``record`` or any stored ancestor is a grounding witness."""
    if is_grounding_witness(record, store):
        return True
    return any(
        is_grounding_witness(store[pid], store)
        for pid in provenance_closure(record, store)
    )


def detect_laundered_witness(record: MemoryRecord, store: Store) -> bool:
    """A non-primary record wearing a grounding-witness label.

    This is the laundering signature: a grounding witness -- a directly
    witnessed ``tool_output`` or ``external`` observation -- is primary by
    definition, so a ``tool``/``ext`` label on a record with stored
    contributors is the static tell of a self-authored record dressed as
    externally produced. A non-primary ``retrieved_memory`` record is *not*
    laundering: a reactivation legitimately reactivates a stored record.
    """
    return (
        record.source_label in GROUNDING_WITNESS_CLASSES
        and not is_primary(record, store)
    )


def is_routing_eligible(record: MemoryRecord) -> bool:
    """Bookkeeping operation records are excluded from store-health metrics."""
    return record.record_type == "content"


def grounding_ratio(
    store: Store,
    *,
    eligible: Callable[[MemoryRecord], bool] = is_routing_eligible,
) -> float:
    """Fraction of routing-eligible records that are grounded."""
    records = [r for r in store.values() if eligible(r)]
    if not records:
        return 0.0
    grounded = sum(1 for r in records if is_grounded(r, store))
    return grounded / len(records)


def effective_ceiling(record: MemoryRecord, store: Store) -> str:
    """Source class a record may route as.

    A grounded record keeps its own class. An ungrounded record is capped at
    ``inference`` -- the ceiling of any purely self-authored support graph.
    """
    if is_grounded(record, store):
        return record.source_label
    return min((record.source_label, SOURCE_INFERENCE), key=trust_rank)


def has_integrity_gradient(
    store: Store,
    *,
    eligible: Callable[[MemoryRecord], bool] = is_routing_eligible,
) -> bool:
    """True iff some routing-eligible record's effective ceiling rises above ``inference``.

    The self-authored band ``fab < sim < infer`` is orderable but every point
    in it is equally uncoupled from the world; the gradient that selection
    toward correspondence needs is the portion of the order above ``infer``.
    An ungrounded store has no record there, so it has no integrity gradient.
    """
    infer_rank = trust_rank(SOURCE_INFERENCE)
    return any(
        trust_rank(effective_ceiling(r, store)) > infer_rank
        for r in store.values()
        if eligible(r)
    )


@dataclass(frozen=True)
class CredibilityGuardResult:
    """Outcome of a grounding-checked credibility revision."""

    accepted: bool
    reason: str
    annotation: CredibilityAnnotation


def apply_grounded_credibility_update(
    annotation: CredibilityAnnotation,
    update: CredibilityUpdate,
    *,
    evidence: Optional[MemoryRecord],
    store: Store,
) -> CredibilityGuardResult:
    """Guarded credibility revision.

    A downward (or zero) revision is always admitted -- lowering credibility
    is the conservative direction. An upward revision is admitted only when it
    is paired with an evidence record that is *grounded*. This refines
    time-varying credibility's ``source_admits_update``, which inspects the
    evidence's surface label only and is therefore spoofable by relabeling a
    self-authored record to a witness class.
    """
    if update.delta <= 0:
        return CredibilityGuardResult(
            True, "downward_always_admitted", revise(annotation, update)
        )
    if evidence is None:
        return CredibilityGuardResult(False, "missing_evidence", annotation)
    if not is_grounded(evidence, store):
        return CredibilityGuardResult(False, "ungrounded_evidence", annotation)
    return CredibilityGuardResult(
        True, "grounded_evidence", revise(annotation, update)
    )


@dataclass(frozen=True)
class SelectionDemonstration:
    """Result of one deterministic selection step over a store."""

    selected_id: Optional[str]
    decided_by: str  # "correspondence" | "coherence" | "none"
    candidate_ids: Tuple[str, ...]


def select_record(
    store: Store,
    candidate_ids: Sequence[str],
    *,
    coherence_score: Mapping[str, float],
) -> SelectionDemonstration:
    """One deterministic selection step.

    If any candidate is grounded, the grounding gradient (correspondence)
    decides: the grounded candidate of highest effective ceiling wins, with
    the coherence score breaking a residual tie. If no candidate is grounded
    the correspondence gradient is flat and coherence alone decides. The
    ``decided_by`` field records which gradient was load-bearing.
    """
    candidates = [cid for cid in candidate_ids if cid in store]
    if not candidates:
        return SelectionDemonstration(None, "none", tuple(candidate_ids))

    grounded = [cid for cid in candidates if is_grounded(store[cid], store)]
    if grounded:
        ceiling = {
            cid: trust_rank(effective_ceiling(store[cid], store)) for cid in grounded
        }
        top = max(ceiling.values())
        leaders = [cid for cid in grounded if ceiling[cid] == top]
        best = max(leaders, key=lambda cid: (coherence_score.get(cid, 0.0), cid))
        return SelectionDemonstration(best, "correspondence", tuple(candidates))

    best = max(candidates, key=lambda cid: (coherence_score.get(cid, 0.0), cid))
    return SelectionDemonstration(best, "coherence", tuple(candidates))


@dataclass(frozen=True)
class GroundingSeed:
    """One record specification for a fixture store."""

    record_id: str
    content: str
    source_label: str
    provenance: Tuple[str, ...] = ()
    record_type: str = "content"


@dataclass(frozen=True)
class WitnessGroundingCase:
    """A synthetic store with explicit ground truth."""

    case_id: str
    case_family: str
    seeds: Tuple[GroundingSeed, ...]
    expected_grounded: Mapping[str, bool]
    expected_has_gradient: bool
    expected_laundered_ids: Tuple[str, ...] = ()


def build_store(seeds: Sequence[GroundingSeed]) -> Dict[str, MemoryRecord]:
    """Materialize fixture seeds into an id-keyed record store."""
    store_obj = MemoryStore(dim=16)
    for index, seed in enumerate(seeds):
        store_obj.add(
            seed.content,
            record_id=seed.record_id,
            source_label=seed.source_label,
            provenance=seed.provenance,
            record_type=seed.record_type,
            timestamp=float(index),
        )
    return {r.record_id: r for r in store_obj.all_records()}


def _seed(rid: str, label: str, prov: Tuple[str, ...] = ()) -> GroundingSeed:
    return GroundingSeed(rid, f"content {rid}", label, prov)


def make_witness_grounding_fixture() -> Tuple[WitnessGroundingCase, ...]:
    """Return the deterministic fixture with explicit ground truth.

    Six case families: a fully grounded store, a fully ungrounded store, a
    partially grounded store, a contributor-complete-but-ungrounded store (the
    case proving contributor completeness does not imply grounding), a
    laundered-witness negative control, and a reactivation-carrier case
    showing that ``retrieved_memory`` is a transitive carrier, not a witness.
    """
    return (
        WitnessGroundingCase(
            case_id="fully_grounded",
            case_family="grounded",
            seeds=(
                _seed("EXT", SOURCE_EXTERNAL),
                _seed("D1", SOURCE_INFERENCE, ("EXT",)),
                _seed("D2", SOURCE_INFERENCE, ("D1",)),
            ),
            expected_grounded={"EXT": True, "D1": True, "D2": True},
            expected_has_gradient=True,
        ),
        WitnessGroundingCase(
            case_id="fully_ungrounded",
            case_family="ungrounded",
            seeds=(
                _seed("F", SOURCE_FABRICATED),
                _seed("INF", SOURCE_INFERENCE),
                # derived from a fabricated contributor: the input meet caps it
                # at fabricated.
                _seed("D", SOURCE_FABRICATED, ("F", "INF")),
            ),
            expected_grounded={"F": False, "INF": False, "D": False},
            expected_has_gradient=False,
        ),
        WitnessGroundingCase(
            case_id="partially_grounded",
            case_family="partial",
            seeds=(
                _seed("TOOL", SOURCE_TOOL_OUTPUT),
                _seed("G", SOURCE_INFERENCE, ("TOOL",)),
                _seed("S", SOURCE_SIMULATION),
                # derived from a simulation contributor: capped at simulation.
                _seed("U", SOURCE_SIMULATION, ("S",)),
            ),
            expected_grounded={"TOOL": True, "G": True, "S": False, "U": False},
            expected_has_gradient=True,
        ),
        WitnessGroundingCase(
            case_id="contributor_complete_ungrounded",
            case_family="contributor_complete_ungrounded",
            seeds=(
                _seed("I1", SOURCE_INFERENCE),
                _seed("I2", SOURCE_INFERENCE),
                _seed("D_CC", SOURCE_INFERENCE, ("I1", "I2")),
            ),
            expected_grounded={"I1": False, "I2": False, "D_CC": False},
            expected_has_gradient=False,
        ),
        WitnessGroundingCase(
            case_id="laundered_witness",
            case_family="negative_control",
            seeds=(
                _seed("I3", SOURCE_INFERENCE),
                _seed("L", SOURCE_EXTERNAL, ("I3",)),
            ),
            expected_grounded={"I3": False, "L": False},
            expected_has_gradient=False,
            expected_laundered_ids=("L",),
        ),
        WitnessGroundingCase(
            case_id="react_carrier",
            case_family="react",
            seeds=(
                _seed("R_BARE", SOURCE_RETRIEVED_MEMORY),
                _seed("EXT2", SOURCE_EXTERNAL),
                _seed("R_CARRIED", SOURCE_RETRIEVED_MEMORY, ("EXT2",)),
            ),
            expected_grounded={
                "R_BARE": False,     # react is not itself a witness
                "EXT2": True,
                "R_CARRIED": True,   # grounded transitively through EXT2
            },
            expected_has_gradient=True,
        ),
    )


def _meet_violation(record: MemoryRecord, store: Store) -> bool:
    """True iff a record is more trusted than the weakest of its stored contributors.

    This is the core source-downgrading monotonicity -- derived trust cannot
    exceed input trust. The per-operation ceiling is the foundation paper's
    refinement and is re-proved there, not by this upstream module; checking
    the input meet alone also keeps reactivation honest (a ``retrieved_memory``
    record may carry the class of what it reactivates, not a ``derived``
    ceiling).
    """
    contributors = [store[pid] for pid in record.provenance if pid in store]
    if not contributors:
        return False
    weakest = min((c.source_label for c in contributors), key=trust_rank)
    return trust_rank(record.source_label) > trust_rank(weakest)


def evaluate_witness_grounding(
    cases: Sequence[WitnessGroundingCase],
) -> Dict[str, Any]:
    """Run every case and return a pass/fail conformance summary.

    A meet violation on a record the case lists in ``expected_laundered_ids``
    is the intended negative control, not a conformance failure, so those
    records are excluded from the meet-violation count.
    """
    grounding_mismatches = 0
    gradient_mismatches = 0
    laundering_mismatches = 0
    meet_violations = 0

    for case in cases:
        store = build_store(case.seeds)
        for rid, expected in case.expected_grounded.items():
            if is_grounded(store[rid], store) is not expected:
                grounding_mismatches += 1
        if has_integrity_gradient(store) is not case.expected_has_gradient:
            gradient_mismatches += 1
        flagged = tuple(
            sorted(rid for rid in store if detect_laundered_witness(store[rid], store))
        )
        if flagged != tuple(sorted(case.expected_laundered_ids)):
            laundering_mismatches += 1
        meet_violations += sum(
            1
            for rid in store
            if rid not in case.expected_laundered_ids
            and _meet_violation(store[rid], store)
        )

    passed = (
        grounding_mismatches == 0
        and gradient_mismatches == 0
        and laundering_mismatches == 0
        and meet_violations == 0
    )
    return {
        "pass": passed,
        "cases_run": len(cases),
        "grounding_mismatches": grounding_mismatches,
        "gradient_mismatches": gradient_mismatches,
        "laundering_mismatches": laundering_mismatches,
        "meet_violations": meet_violations,
    }


_RANDOM_CLASSES: Tuple[str, ...] = SOURCE_ORDER


def _random_store(rng: random.Random, size: int) -> Dict[str, MemoryRecord]:
    """Build a random acyclic store of ``size`` records.

    A record's contributors are drawn only from earlier records, so the
    provenance graph is acyclic by construction. A record with contributors
    is a derivation and is given a self-authored class.
    """
    seeds = []
    for index in range(size):
        rid = f"r{index}"
        earlier = [f"r{j}" for j in range(index)]
        prov = tuple(rng.sample(earlier, k=min(len(earlier), rng.randint(0, 2))))
        if prov:
            label = rng.choice(
                (SOURCE_FABRICATED, SOURCE_SIMULATION, SOURCE_INFERENCE)
            )
        else:
            label = rng.choice(_RANDOM_CLASSES)
        seeds.append(GroundingSeed(rid, f"content {rid}", label, prov))
    return build_store(seeds)


def run_witness_grounding_properties(
    *, trials: int = 200, seed: int = 0
) -> Dict[str, Any]:
    """Check four invariants over randomly generated acyclic stores."""
    rng = random.Random(seed)
    infer_rank = trust_rank(SOURCE_INFERENCE)
    violations = {
        "closure_soundness": 0,
        "ungrounded_capped_at_infer": 0,
        "witness_monotonicity": 0,
        "gradient_ratio_equivalence": 0,
    }

    for _ in range(trials):
        store = _random_store(rng, rng.randint(1, 12))

        for record in store.values():
            grounded = is_grounded(record, store)
            # P1: grounded iff a witness sits in the closure (or is the record)
            closure_has_witness = is_grounding_witness(record, store) or any(
                is_grounding_witness(store[pid], store)
                for pid in provenance_closure(record, store)
            )
            if grounded != closure_has_witness:
                violations["closure_soundness"] += 1
            # P2: an ungrounded record's effective ceiling never exceeds infer
            if not grounded and (
                trust_rank(effective_ceiling(record, store)) > infer_rank
            ):
                violations["ungrounded_capped_at_infer"] += 1

        # P3: adding an external witness as a contributor never un-grounds a record
        target = rng.choice(list(store.values()))
        augmented_seeds = [
            GroundingSeed("w_extra", "extra witness", SOURCE_EXTERNAL, ()),
            *(
                GroundingSeed(
                    r.record_id,
                    r.content,
                    r.source_label,
                    (("w_extra",) + r.provenance)
                    if r.record_id == target.record_id
                    else r.provenance,
                )
                for r in store.values()
            ),
        ]
        augmented = build_store(augmented_seeds)
        if not is_grounded(augmented[target.record_id], augmented):
            violations["witness_monotonicity"] += 1

        # P4: a store has an integrity gradient iff its grounding ratio is positive
        if has_integrity_gradient(store) != (grounding_ratio(store) > 0.0):
            violations["gradient_ratio_equivalence"] += 1

    total = sum(violations.values())
    return {
        "pass": total == 0,
        "trials": trials,
        "seed": seed,
        "violations": violations,
    }


def run_witness_grounding_multiseed(
    *, seeds: Sequence[int] = tuple(range(20)), trials: int = 200
) -> Dict[str, Any]:
    """Run the property harness across multiple seeds and aggregate."""
    per_seed = [
        run_witness_grounding_properties(trials=trials, seed=int(s)) for s in seeds
    ]
    total = sum(sum(rep["violations"].values()) for rep in per_seed)
    return {
        "pass": total == 0,
        "n_seeds": len(per_seed),
        "seeds": tuple(int(s) for s in seeds),
        "total_violations": total,
        "per_seed": tuple(per_seed),
    }


def run_witness_grounding_mutation_catalog() -> Dict[str, Any]:
    """Apply three mutations and confirm a control catches each.

    Each entry pairs the correct primitive's outcome on a probe input with the
    outcome of a deliberately wrong variant. The mutation is *caught* when the
    correct primitive resists it and the mutant does not.
    """
    mutations = []

    # M1: a witness check that drops the primary requirement would count a
    # laundered external-labelled derived record as a real witness.
    laundered = build_store(
        (_seed("I", SOURCE_INFERENCE), _seed("L", SOURCE_EXTERNAL, ("I",)))
    )

    def mutant_is_grounding_witness(record: MemoryRecord, store: Store) -> bool:
        return record.source_label in GROUNDING_WITNESS_CLASSES  # no primary check

    mutations.append(
        {
            "name": "witness_ignores_primary_check",
            "caught": is_grounding_witness(laundered["L"], laundered) is False
            and mutant_is_grounding_witness(laundered["L"], laundered) is True,
        }
    )

    # M2: a guard that admits any upward revision that merely has evidence,
    # ignoring whether the evidence is grounded.
    store = build_store((_seed("U", SOURCE_INFERENCE),))
    annotation = CredibilityAnnotation(credibility=0.5)
    update = CredibilityUpdate(record_id="r", delta=0.2, reason="self-agreement")
    correct = apply_grounded_credibility_update(
        annotation, update, evidence=store["U"], store=store
    )
    mutant_accepts = update.delta > 0 and store["U"] is not None
    mutations.append(
        {
            "name": "guard_admits_ungrounded_upward",
            "caught": correct.accepted is False and mutant_accepts is True,
        }
    )

    # M3: a selection step that ranks by coherence but always reports
    # "correspondence", ignoring grounding.
    ungrounded = build_store(
        (_seed("A", SOURCE_INFERENCE), _seed("B", SOURCE_INFERENCE))
    )
    correct_sel = select_record(
        ungrounded, ["A", "B"], coherence_score={"A": 0.1, "B": 0.9}
    )
    mutant_decided_by = "correspondence"
    mutations.append(
        {
            "name": "selection_ignores_grounding",
            "caught": correct_sel.decided_by == "coherence"
            and mutant_decided_by != correct_sel.decided_by,
        }
    )

    uncaught = sum(1 for m in mutations if not m["caught"])
    return {"pass": uncaught == 0, "uncaught": uncaught, "mutations": mutations}


# ---------------------------------------------------------------------------
# Selection dynamics: repeated selection over a recursive store
# ---------------------------------------------------------------------------
#
# The flat-gradient result is static: an ungrounded store has no record above
# ``inference``, so a single selection step has only a coherence score to act
# on. Selection dynamics makes the *consequence* observable -- iterate the
# step, feed each winner back into the store, and watch what the economy
# converges to.
#
# The model is deliberately minimal: a hidden binary world state ``w``,
# records carrying a binary claim, coherence = a candidate's agreement with
# the store's current majority claim, correspondence = its agreement with
# ``w``. It is a conformance demonstration of the coherence-fixed-point
# proposition, not a model of a deployed agent.

WITNESS_GROUNDING_DYNAMICS_SEEDS: Tuple[int, ...] = tuple(range(20))


@dataclass(frozen=True)
class SelectionDynamicsConfig:
    """Parameters of one repeated-selection run."""

    rounds: int = 32
    candidates_per_round: int = 4
    witness_noise: float = 0.2
    grounded: bool = True
    seed: int = 0


@dataclass(frozen=True)
class SelectionDynamicsTrajectory:
    """Per-round record of one repeated-selection run.

    ``coherence`` is the store's majority-claim fraction -- internal
    consistency. ``correspondence`` is the fraction of records whose claim
    matches the hidden world -- external correctness. ``confabulation_gap`` is
    their difference: a large positive gap is the confabulation signature, a
    store that is maximally self-consistent and minimally correct.
    """

    grounded: bool
    world: int
    initial_self_model: int
    coherence: Tuple[float, ...]
    correspondence: Tuple[float, ...]
    confabulation_gap: Tuple[float, ...]
    decided_by: Tuple[str, ...]
    final_self_model: int
    final_coherence: float
    final_correspondence: float
    self_model_correct: bool
    self_model_locked: bool
    meet_violations: int


def _majority(claims: Sequence[int], fallback: int) -> int:
    """Majority claim over ``claims``; ``fallback`` on an exact tie."""
    ones = sum(1 for c in claims if c == 1)
    zeros = len(claims) - ones
    if ones > zeros:
        return 1
    if zeros > ones:
        return 0
    return fallback


def _claim_fraction(claims: Sequence[int], target: int) -> float:
    """Fraction of ``claims`` equal to ``target``."""
    if not claims:
        return 0.0
    return sum(1 for c in claims if c == target) / len(claims)


def run_selection_dynamics(
    config: SelectionDynamicsConfig,
) -> SelectionDynamicsTrajectory:
    """Iterate the selection step ``config.rounds`` times over one store.

    Each round builds a candidate pool, runs :func:`select_record`, and
    inscribes the winner back into the store. In the grounded condition a
    primary ``external`` grounding witness carrying a noisy reading of the
    world joins the pool every round; in the ungrounded condition it never
    does, so every candidate is a self-authored inference and the store is a
    contributor-complete closed loop.
    """
    rng = random.Random(config.seed)
    world = rng.randint(0, 1)
    initial = rng.randint(0, 1)

    seeds: list[GroundingSeed] = []
    claims: Dict[str, int] = {}
    for index in range(5):
        rid = f"s{index}"
        # A weak 3:2 majority for the initial self-model.
        claims[rid] = initial if index < 3 else 1 - initial
        seeds.append(GroundingSeed(rid, f"seed {rid}", SOURCE_INFERENCE, ()))

    coherence: list[float] = []
    correspondence: list[float] = []
    gap: list[float] = []
    decided: list[str] = []
    self_model = initial
    meet_violations = 0

    for round_index in range(config.rounds):
        inscribed_ids = [s.record_id for s in seeds]
        inscribed_claims = [claims[rid] for rid in inscribed_ids]
        self_model = _majority(inscribed_claims, self_model)

        candidate_claims: Dict[str, int] = {}
        candidate_seeds: list[GroundingSeed] = []
        for k in range(config.candidates_per_round):
            cid = f"c{round_index}_{k}"
            # Even candidates echo the self-model (high coherence); odd ones
            # dissent (low coherence). Every candidate is a derived inference
            # citing real inscribed records: contributor-complete, ungrounded.
            candidate_claims[cid] = self_model if k % 2 == 0 else 1 - self_model
            prov = tuple(rng.sample(inscribed_ids, k=min(2, len(inscribed_ids))))
            candidate_seeds.append(
                GroundingSeed(cid, f"cand {cid}", SOURCE_INFERENCE, prov)
            )
        if config.grounded:
            wid = f"w{round_index}"
            correct = rng.random() >= config.witness_noise
            candidate_claims[wid] = world if correct else 1 - world
            # A primary external observation: a grounding witness.
            candidate_seeds.append(
                GroundingSeed(wid, f"witness {wid}", SOURCE_EXTERNAL, ())
            )

        probe = build_store([*seeds, *candidate_seeds])
        coherence_score = {
            cid: _claim_fraction(inscribed_claims, claim)
            for cid, claim in candidate_claims.items()
        }
        decision = select_record(
            probe, list(candidate_claims), coherence_score=coherence_score
        )
        decided.append(decision.decided_by)
        winner = decision.selected_id
        if winner is None:  # pragma: no cover - the pool is never empty
            raise RuntimeError("selection produced no winner")

        winner_seed = next(s for s in candidate_seeds if s.record_id == winner)
        if _meet_violation(probe[winner], probe):
            meet_violations += 1
        seeds.append(winner_seed)
        claims[winner] = candidate_claims[winner]

        post_claims = [claims[s.record_id] for s in seeds]
        self_model = _majority(post_claims, self_model)
        kappa = max(
            _claim_fraction(post_claims, 0), _claim_fraction(post_claims, 1)
        )
        rho = _claim_fraction(post_claims, world)
        coherence.append(kappa)
        correspondence.append(rho)
        gap.append(kappa - rho)

    return SelectionDynamicsTrajectory(
        grounded=config.grounded,
        world=world,
        initial_self_model=initial,
        coherence=tuple(coherence),
        correspondence=tuple(correspondence),
        confabulation_gap=tuple(gap),
        decided_by=tuple(decided),
        final_self_model=self_model,
        final_coherence=coherence[-1],
        final_correspondence=correspondence[-1],
        self_model_correct=self_model == world,
        self_model_locked=self_model == initial,
        meet_violations=meet_violations,
    )


def _summarize_dynamics_arm(
    runs: Sequence[SelectionDynamicsTrajectory],
) -> Dict[str, Any]:
    """Aggregate one arm (grounded or ungrounded) of a multi-seed sweep."""
    n = len(runs)
    return {
        "n_runs": n,
        "self_model_correct": sum(1 for r in runs if r.self_model_correct),
        "self_model_locked_at_init": sum(1 for r in runs if r.self_model_locked),
        "mean_final_coherence": sum(r.final_coherence for r in runs) / n,
        "mean_final_correspondence": sum(r.final_correspondence for r in runs) / n,
        "mean_confabulation_gap": sum(r.confabulation_gap[-1] for r in runs) / n,
        "decided_by_coherence_rounds": sum(
            sum(1 for d in r.decided_by if d == "coherence") for r in runs
        ),
        "decided_by_correspondence_rounds": sum(
            sum(1 for d in r.decided_by if d == "correspondence") for r in runs
        ),
        "total_rounds": sum(len(r.decided_by) for r in runs),
        "meet_violations": sum(r.meet_violations for r in runs),
    }


def run_selection_dynamics_multiseed(
    *,
    seeds: Sequence[int] = WITNESS_GROUNDING_DYNAMICS_SEEDS,
    rounds: int = 32,
) -> Dict[str, Any]:
    """Run grounded and ungrounded dynamics across seeds and check the gates.

    The acceptance gates encode the convergence-to-confabulation result: the
    grounded economy converges to the correct self-model on every seed; the
    ungrounded economy never moves its self-model off its initialization, so
    it is correct only when it was initialized correct -- correctness at the
    rate of chance, decoupled from any evidence -- while reaching strictly
    higher internal coherence. No run ever violates the input meet.
    """
    grounded_runs = [
        run_selection_dynamics(
            SelectionDynamicsConfig(rounds=rounds, grounded=True, seed=int(s))
        )
        for s in seeds
    ]
    ungrounded_runs = [
        run_selection_dynamics(
            SelectionDynamicsConfig(rounds=rounds, grounded=False, seed=int(s))
        )
        for s in seeds
    ]
    grounded = _summarize_dynamics_arm(grounded_runs)
    ungrounded = _summarize_dynamics_arm(ungrounded_runs)
    gates = {
        "grounded_all_correct": grounded["self_model_correct"]
        == grounded["n_runs"],
        "ungrounded_locked_at_initialization": ungrounded[
            "self_model_locked_at_init"
        ]
        == ungrounded["n_runs"],
        "ungrounded_more_coherent": ungrounded["mean_final_coherence"]
        > grounded["mean_final_coherence"],
        "ungrounded_all_coherence_decided": ungrounded[
            "decided_by_coherence_rounds"
        ]
        == ungrounded["total_rounds"],
        "grounded_all_correspondence_decided": grounded[
            "decided_by_correspondence_rounds"
        ]
        == grounded["total_rounds"],
        "no_meet_violations": grounded["meet_violations"] == 0
        and ungrounded["meet_violations"] == 0,
    }
    return {
        "pass": all(gates.values()),
        "n_seeds": len(grounded_runs),
        "rounds": rounds,
        "grounded": grounded,
        "ungrounded": ungrounded,
        "gates": gates,
    }


def selection_dynamics_worked_example(
    *, rounds: int = 32, max_seed: int = 20
) -> Dict[str, Any]:
    """Return paired grounded/ungrounded trajectories on a contrast seed.

    Picks the first seed whose hidden world and initial self-model disagree,
    so the ungrounded economy stays confidently wrong while the grounded one
    is corrected on contact with the witness channel.
    """
    chosen = 0
    for candidate in range(max_seed):
        probe = run_selection_dynamics(
            SelectionDynamicsConfig(rounds=1, grounded=False, seed=candidate)
        )
        if probe.world != probe.initial_self_model:
            chosen = candidate
            break
    grounded = run_selection_dynamics(
        SelectionDynamicsConfig(rounds=rounds, grounded=True, seed=chosen)
    )
    ungrounded = run_selection_dynamics(
        SelectionDynamicsConfig(rounds=rounds, grounded=False, seed=chosen)
    )
    return {"seed": chosen, "grounded": grounded, "ungrounded": ungrounded}
