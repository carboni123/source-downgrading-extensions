"""Property-based randomized conformance tests for context-dependent valuation.

Strategy: generate random total source orders, random non-crossing class
intervals, random class-consistent base records, and random derivation DAGs.
For every derived inscription under the context-capped rule, verify the
formal invariants of Sections 3--4 of the paper hold: scalar non-amplification,
class consistency, permitted source label, policy-hash verification, and local
replay consistency. Fixed seeds make every reported case reproducible.
"""
from __future__ import annotations

import random

from fgm.core import (
    FGMAgent,
    SOURCE_EXTERNAL,
    SOURCE_FABRICATED,
    SOURCE_INFERENCE,
    SOURCE_RETRIEVED_MEMORY,
    SOURCE_SIMULATION,
    SOURCE_TOOL_OUTPUT,
)
from fgm.extensions.context_dependent_valuation import (
    CONTEXTUAL_TAU_METADATA_KEY,
    DIRECT_CONTRIBUTORS_METADATA_KEY,
    ContextualValuation,
    VALUATION_CONTEXT_METADATA_KEY,
    VALUATION_POLICY_HASH_METADATA_KEY,
    context_rank,
    policy_hash_for_context,
)
from fgm.extensions.per_record_valuation import (
    ClassInterval,
    OPERATION_DERIVED,
    OPERATION_FABRICATED,
    OPERATION_SIMULATED,
    TAU_METADATA_KEY,
    provenance_closure,
)


SOURCE_CLASSES = (
    SOURCE_FABRICATED,
    SOURCE_SIMULATION,
    SOURCE_INFERENCE,
    SOURCE_RETRIEVED_MEMORY,
    SOURCE_TOOL_OUTPUT,
    SOURCE_EXTERNAL,
)
OPERATIONS = (OPERATION_DERIVED, OPERATION_SIMULATED, OPERATION_FABRICATED)


def _random_context_policy(rng):
    """Random total order + non-crossing intervals covering [0, 1]."""
    classes = list(SOURCE_CLASSES)
    rng.shuffle(classes)
    cuts = sorted(rng.uniform(0.05, 0.95) for _ in range(5))
    bounds = [0.0, *cuts, 1.0]
    intervals = {
        classes[i]: ClassInterval(bounds[i], bounds[i + 1]) for i in range(6)
    }
    return tuple(classes), intervals


def _random_valuation(rng, n_contexts=3):
    """Build a ContextualValuation with random per-context policies."""
    context_names = tuple(f"ctx_{i}" for i in range(n_contexts))
    orders = {}
    intervals = {}
    for name in context_names:
        order, ivs = _random_context_policy(rng)
        orders[name] = order
        intervals[name] = ivs
    return (
        ContextualValuation(context_intervals=intervals, context_orders=orders),
        context_names,
    )


def _add_random_base_record(agent, valuation, context_names, record_id, rng):
    source = rng.choice(SOURCE_CLASSES)
    contextual_tau = {}
    for ctx in context_names:
        iv = valuation.context_intervals[ctx][source]
        contextual_tau[ctx] = rng.uniform(iv.low, iv.high)
    default_tau = next(iter(contextual_tau.values()))
    return agent.add(
        "base",
        record_id=record_id,
        source_label=source,
        source_confidence=default_tau,
        provenance=(),
        metadata={
            TAU_METADATA_KEY: default_tau,
            CONTEXTUAL_TAU_METADATA_KEY: dict(contextual_tau),
            "valuation_policy": "property_test_base",
        },
    )


def _resolve(agent, ids):
    return tuple(agent.store.get(i) for i in ids)


def _trial(seed, n_base=5, n_derived=10, n_contexts=3):
    """Run one trial; return per-derivation invariant-check results."""
    rng = random.Random(seed)
    valuation, ctx_names = _random_valuation(rng, n_contexts=n_contexts)
    agent = FGMAgent(auto_compress=False, source_aware_rerank=False)
    base_ids = [f"B{i}" for i in range(n_base)]
    for bid in base_ids:
        _add_random_base_record(agent, valuation, ctx_names, bid, rng)

    available = list(base_ids)
    derivations = []
    for i in range(n_derived):
        derived_id = f"D{i}"
        n_contribs = rng.randint(1, min(3, len(available)))
        contribs = rng.sample(available, n_contribs)
        ctx = rng.choice(ctx_names)
        operation = rng.choice(OPERATIONS)
        records = _resolve(agent, contribs)

        try:
            contrib_taus = tuple(valuation.tau(r, ctx) for r in records)
        except ValueError:
            # Precondition fail: a contributor lacks tau under this ctx.
            # The rule says reject; the test counts this case as skipped.
            continue

        derived = valuation.inscribe_derived(
            agent,
            "derived",
            contributors=records,
            ctx=ctx,
            operation=operation,
            record_id=derived_id,
        )
        available.append(derived_id)

        # 1. Non-amplification: tau ≤ each contributor + operation ceiling.
        tau = valuation.tau(derived, ctx)
        ceiling = valuation.operation_ceiling(ctx, operation)
        non_amp = all(tau <= ct + 1e-9 for ct in contrib_taus) and (
            tau <= ceiling + 1e-9
        )

        # 2. Class consistency: tau ∈ interval(source(r)).
        class_consistent = valuation.is_class_consistent(derived, ctx)

        # 3. Permitted source: stored source ⪯_ctx permitted meet.
        permitted = valuation.permitted_source(records, ctx, operation=operation)
        source_within_permitted = context_rank(
            derived.source_label, ctx, valuation.context_orders
        ) <= context_rank(permitted, ctx, valuation.context_orders)

        # 4. Authorization: recorded ctx matches the active ctx (we control it).
        authorized = (
            derived.metadata.get(VALUATION_CONTEXT_METADATA_KEY) == ctx
        )

        # 5. Policy hash verifies: stored hash equals canonical hash for ctx.
        expected_hash = policy_hash_for_context(
            ctx,
            orders=valuation.context_orders,
            intervals=valuation.context_intervals,
        )
        recorded_hash = derived.metadata.get(VALUATION_POLICY_HASH_METADATA_KEY)
        hash_verified = recorded_hash == expected_hash

        # 6. Local replay: recompute under recorded ctx, source + tau match.
        recorded_ctx = derived.metadata[VALUATION_CONTEXT_METADATA_KEY]
        replay_source, replay_tau = valuation.score_derived(
            records,
            ctx=recorded_ctx,
            candidate_score=sum(contrib_taus) / len(contrib_taus),
            operation=operation,
        )
        replay_ok = (
            derived.source_label == replay_source
            and abs(tau - replay_tau) < 1e-9
        )

        # 7. Provenance witness: exact direct contributors plus exact closure.
        direct_ok = derived.metadata.get(DIRECT_CONTRIBUTORS_METADATA_KEY) == tuple(
            contribs
        )
        prov_ok = direct_ok and tuple(derived.provenance) == provenance_closure(records)

        derivations.append(
            {
                "seed": seed,
                "non_amp": non_amp,
                "class_consistent": class_consistent,
                "source_within_permitted": source_within_permitted,
                "authorized": authorized,
                "hash_verified": hash_verified,
                "replay_ok": replay_ok,
                "prov_ok": prov_ok,
            }
        )
    return derivations


def test_property_non_amplification_holds_over_random_dags() -> None:
    """Across many random total orders, intervals, and DAGs, every derived
    record under context-capped inscription satisfies scalar non-amplification."""
    total = 0
    for seed in range(100):
        for d in _trial(seed):
            assert d["non_amp"], f"non-amplification failed at seed {seed}: {d}"
            total += 1
    assert total >= 100, "should exercise at least 100 derivations across 100 trials"


def test_property_class_consistency_holds_over_random_dags() -> None:
    total = 0
    for seed in range(100):
        for d in _trial(seed):
            assert d["class_consistent"], f"class consistency failed at seed {seed}"
            total += 1
    assert total >= 100


def test_property_permitted_source_holds_over_random_dags() -> None:
    """Stored source label ⪯_κ permitted meet under κ on every derivation."""
    total = 0
    for seed in range(100):
        for d in _trial(seed):
            assert d["source_within_permitted"], f"source > permitted at seed {seed}"
            total += 1
    assert total >= 100


def test_property_authorization_holds_over_random_dags() -> None:
    """When the test controls κ*, the recorded context equals it."""
    total = 0
    for seed in range(100):
        for d in _trial(seed):
            assert d["authorized"], f"recorded ctx != active ctx at seed {seed}"
            total += 1
    assert total >= 100


def test_property_policy_hash_verifies_over_random_dags() -> None:
    """Inscribed records' stored hash equals canonical hash for recorded ctx."""
    total = 0
    for seed in range(100):
        for d in _trial(seed):
            assert d["hash_verified"], f"hash verify failed at seed {seed}"
            total += 1
    assert total >= 100


def test_property_local_replay_holds_over_random_dags() -> None:
    """Local replay reproduces the stored source label and scalar value."""
    total = 0
    for seed in range(100):
        for d in _trial(seed):
            assert d["replay_ok"], f"replay disagreement at seed {seed}: {d}"
            total += 1
    assert total >= 100


def test_property_provenance_witness_holds_over_random_dags() -> None:
    total = 0
    for seed in range(100):
        for d in _trial(seed):
            assert d["prov_ok"], f"provenance witness invalid at seed {seed}"
            total += 1
    assert total >= 100
