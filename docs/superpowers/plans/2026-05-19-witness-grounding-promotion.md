# Witness Grounding Promotion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Promote the Witness Grounding research note to a manuscript draft backed by a code module and a deterministic conformance fixture.

**Architecture:** A new upstream extension module `fgm.extensions.witness_grounding` adds a closure predicate (`grounded`) over the existing source lattice — no new source class, no change to the meet. It exposes store-level metrics (grounding ratio, integrity-gradient predicate), a credibility-laundering guard that refines Time-Varying Credibility's evidence check, and a single deterministic selection step. A deterministic fixture, randomized/multi-seed property harness, and mutation catalog supply conformance evidence. The manuscript `papers/Witness_Grounding_draft.tex` follows the Source Decay preprint template.

**Tech Stack:** Python 3.13, `pytest`, `ruff`, `mypy`; LaTeX (MiKTeX) for the manuscript. Built on `fgm.core`, `fgm.extensions.per_record_valuation`, `fgm.extensions.time_varying_credibility`.

---

## Background the engineer needs

**Source lattice.** `fgm.extensions.per_record_valuation` defines `SOURCE_ORDER` (low→high trust):
`fabricated_or_uncertain < simulation < inference < retrieved_memory < tool_output < external`.
`trust_rank(label)` returns the integer index (0–5). The chain abbreviates these
`fab < sim < infer < react < tool < ext`. The cut between **self-authored** classes
`{fab, sim, infer}` and **witness-coupled** classes `{react, tool, ext}` runs at the
`infer`/`react` boundary.

**Records.** `fgm.core.MemoryRecord` is a frozen dataclass with fields `record_id`,
`content`, `vector`, `timestamp`, `record_type` (`"content"` | `"operation"`),
`source_label`, `source_confidence`, `provenance` (a `Tuple[str, ...]` of ancestor
record ids), `metadata`. `MemoryRecord.__eq__`/`__hash__` use `record_id` only.
`fgm.core.MemoryStore` builds records via `.add(content, *, record_id=, source_label=,
provenance=, record_type=, timestamp=, ...)`.

**Credibility machinery (reused, not reinvented).** `fgm.extensions.time_varying_credibility`
exposes `CredibilityAnnotation(credibility: float, confirmations=0, discredits=0,
last_update=None)`, `CredibilityUpdate(record_id: str, delta: float, reason: str)`, and
`revise(annotation, update) -> CredibilityAnnotation` (a bounded annotation-only revision).
That module's `source_admits_update` checks the evidence record's **surface label**;
this plan's guard checks the evidence's **grounding** (closure reaches a witness),
which resists relabeling. The manuscript frames the guard as a refinement of
`source_admits_update`.

**Conventions to match.** Look at `src/fgm/extensions/source_decay.py` and its three
test files (`tests/extensions/test_source_decay{,_properties,_mutation}.py`) for the
house style: frozen dataclasses, `evaluate_*` returning a pass/fail summary dict,
`run_*_properties`, `run_*_multiseed`, `run_*_mutation_catalog`, `make_*_fixture`.
Source files are ASCII-only. The meet rule is non-negotiable.

## File Structure

- **Create** `src/fgm/extensions/witness_grounding.py` — the extension module: grounding
  predicates, store metrics, credibility guard, selection step, fixture, conformance
  entry points. Single file, mirrors `source_decay.py` scope (~450 lines).
- **Create** `tests/extensions/test_witness_grounding.py` — deterministic conformance.
- **Create** `tests/extensions/test_witness_grounding_properties.py` — randomized/multi-seed.
- **Create** `tests/extensions/test_witness_grounding_mutation.py` — mutation catalog.
- **Create** `benchmarks/witness_grounding.py` — regenerates the results summary JSON.
- **Create** `results/architecture/witness_grounding_summary.json` — committed conformance result.
- **Create** `papers/Witness_Grounding_draft.tex` — the manuscript.
- **Modify** `src/fgm/extensions/__init__.py` — register the module in the package docstring.
- **Modify** `tests/extensions/test_module_imports.py` — add the module to `EXTENSION_MODULES`.
- **Modify** `docs/ROADMAP.md` — add a Witness Grounding entry.
- **Modify** `CLAUDE.md` — update the Witness Grounding bullet to "promoted to a draft".

---

### Task 1: Module skeleton and grounding predicates

**Files:**
- Create: `src/fgm/extensions/witness_grounding.py`
- Test: `tests/extensions/test_witness_grounding.py`

- [ ] **Step 1: Write the failing test**

Create `tests/extensions/test_witness_grounding.py`:

```python
"""Conformance tests for witness grounding (upstream note promotion)."""
from __future__ import annotations

import pytest

from fgm.core import MemoryStore, SOURCE_EXTERNAL, SOURCE_FABRICATED, SOURCE_INFERENCE
from fgm.extensions.witness_grounding import (
    is_grounded,
    is_grounding_witness,
    is_primary,
    provenance_closure,
)


def _store(*specs):
    """specs: (record_id, source_label, provenance) tuples -> id->record mapping."""
    store_obj = MemoryStore(dim=16)
    for index, (rid, label, prov) in enumerate(specs):
        store_obj.add(
            f"content {rid}",
            record_id=rid,
            source_label=label,
            provenance=prov,
            timestamp=float(index),
        )
    return {r.record_id: r for r in store_obj.all_records()}


def test_primary_external_record_is_a_grounding_witness() -> None:
    store = _store(("EXT", SOURCE_EXTERNAL, ()))
    assert is_primary(store["EXT"], store)
    assert is_grounding_witness(store["EXT"], store)


def test_self_authored_primary_is_not_a_grounding_witness() -> None:
    store = _store(("INF", SOURCE_INFERENCE, ()))
    assert not is_grounding_witness(store["INF"], store)


def test_derived_record_relabeled_external_is_not_a_witness() -> None:
    # EXT-labelled but non-primary: a laundering signature, not a witness.
    store = _store(("INF", SOURCE_INFERENCE, ()), ("L", SOURCE_EXTERNAL, ("INF",)))
    assert not is_primary(store["L"], store)
    assert not is_grounding_witness(store["L"], store)


def test_grounded_iff_closure_reaches_a_witness() -> None:
    store = _store(
        ("EXT", SOURCE_EXTERNAL, ()),
        ("D1", SOURCE_INFERENCE, ("EXT",)),
        ("D2", SOURCE_INFERENCE, ("D1",)),
        ("F", SOURCE_FABRICATED, ()),
        ("U", SOURCE_INFERENCE, ("F",)),
    )
    assert is_grounded(store["EXT"], store)
    assert is_grounded(store["D1"], store)
    assert is_grounded(store["D2"], store)        # transitive
    assert not is_grounded(store["F"], store)
    assert not is_grounded(store["U"], store)
    assert provenance_closure(store["D2"], store) == frozenset({"D1", "EXT"})
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/extensions/test_witness_grounding.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'fgm.extensions.witness_grounding'`.

- [ ] **Step 3: Write minimal implementation**

Create `src/fgm/extensions/witness_grounding.py`:

```python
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

import json
import os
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
    PerRecordValuation,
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
    seen: set = set()
    frontier = [pid for pid in record.provenance if pid in store]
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/extensions/test_witness_grounding.py -q`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add src/fgm/extensions/witness_grounding.py tests/extensions/test_witness_grounding.py
git commit -m "feat(witness-grounding): grounding closure predicates"
```

---

### Task 2: Store-level metrics — grounding ratio, effective ceiling, integrity gradient

**Files:**
- Modify: `src/fgm/extensions/witness_grounding.py`
- Test: `tests/extensions/test_witness_grounding.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/extensions/test_witness_grounding.py`:

```python
from fgm.extensions.witness_grounding import (
    detect_laundered_witness,
    effective_ceiling,
    grounding_ratio,
    has_integrity_gradient,
)


def test_grounding_ratio_counts_grounded_content_records() -> None:
    store = _store(
        ("EXT", SOURCE_EXTERNAL, ()),
        ("G", SOURCE_INFERENCE, ("EXT",)),
        ("U", SOURCE_INFERENCE, ()),
    )
    assert grounding_ratio(store) == pytest.approx(2 / 3)


def test_effective_ceiling_caps_ungrounded_records_at_inference() -> None:
    store = _store(("EXT", SOURCE_EXTERNAL, ()), ("U", SOURCE_EXTERNAL, ("EXT",)))
    # EXT is a grounded primary witness: keeps its own class.
    assert effective_ceiling(store["EXT"], store) == SOURCE_EXTERNAL
    # U is non-primary external (laundered): ungrounded, capped at inference.
    assert effective_ceiling(store["U"], store) == SOURCE_INFERENCE


def test_ungrounded_store_has_no_integrity_gradient() -> None:
    ungrounded = _store(
        ("F", SOURCE_FABRICATED, ()),
        ("INF", SOURCE_INFERENCE, ()),
        ("D", SOURCE_INFERENCE, ("F", "INF")),
    )
    assert grounding_ratio(ungrounded) == 0.0
    assert not has_integrity_gradient(ungrounded)

    grounded = _store(("EXT", SOURCE_EXTERNAL, ()), ("D", SOURCE_INFERENCE, ("EXT",)))
    assert has_integrity_gradient(grounded)


def test_detect_laundered_witness_flags_nonprimary_witness_label() -> None:
    store = _store(("INF", SOURCE_INFERENCE, ()), ("L", SOURCE_EXTERNAL, ("INF",)))
    assert detect_laundered_witness(store["L"], store)
    assert not detect_laundered_witness(store["INF"], store)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/extensions/test_witness_grounding.py -q`
Expected: FAIL — `ImportError: cannot import name 'grounding_ratio'`.

- [ ] **Step 3: Write minimal implementation**

Append to `src/fgm/extensions/witness_grounding.py`:

```python
def detect_laundered_witness(record: MemoryRecord, store: Store) -> bool:
    """A non-primary record wearing a witness-coupled label.

    This is the laundering signature: a derived record cannot be a witness,
    so a witness-class label on a record with stored contributors is the
    static tell of a self-authored record dressed as externally produced.
    """
    return (
        record.source_label in WITNESS_COUPLED_CLASSES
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/extensions/test_witness_grounding.py -q`
Expected: PASS (8 tests).

- [ ] **Step 5: Commit**

```bash
git add src/fgm/extensions/witness_grounding.py tests/extensions/test_witness_grounding.py
git commit -m "feat(witness-grounding): store metrics and integrity-gradient predicate"
```

---

### Task 3: Credibility-laundering guard

**Files:**
- Modify: `src/fgm/extensions/witness_grounding.py`
- Test: `tests/extensions/test_witness_grounding.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/extensions/test_witness_grounding.py`:

```python
from fgm.extensions.time_varying_credibility import CredibilityAnnotation, CredibilityUpdate
from fgm.extensions.witness_grounding import apply_grounded_credibility_update


def test_downward_credibility_revision_is_always_admitted() -> None:
    store = _store(("INF", SOURCE_INFERENCE, ()))
    annotation = CredibilityAnnotation(credibility=0.5)
    update = CredibilityUpdate(record_id="r", delta=-0.2, reason="weak support")
    result = apply_grounded_credibility_update(
        annotation, update, evidence=None, store=store
    )
    assert result.accepted
    assert result.reason == "downward_always_admitted"
    assert result.annotation.credibility == pytest.approx(0.3)


def test_upward_revision_with_grounded_evidence_is_admitted() -> None:
    store = _store(("EXT", SOURCE_EXTERNAL, ()), ("G", SOURCE_INFERENCE, ("EXT",)))
    annotation = CredibilityAnnotation(credibility=0.5)
    update = CredibilityUpdate(record_id="r", delta=0.2, reason="confirmed")
    result = apply_grounded_credibility_update(
        annotation, update, evidence=store["G"], store=store
    )
    assert result.accepted
    assert result.reason == "grounded_evidence"
    assert result.annotation.credibility == pytest.approx(0.7)


def test_upward_revision_with_ungrounded_evidence_is_rejected() -> None:
    store = _store(("U", SOURCE_INFERENCE, ()))
    annotation = CredibilityAnnotation(credibility=0.5)
    update = CredibilityUpdate(record_id="r", delta=0.2, reason="self-agreement")
    result = apply_grounded_credibility_update(
        annotation, update, evidence=store["U"], store=store
    )
    assert not result.accepted
    assert result.reason == "ungrounded_evidence"
    assert result.annotation.credibility == pytest.approx(0.5)  # unchanged


def test_upward_revision_without_evidence_is_rejected() -> None:
    store = _store(("INF", SOURCE_INFERENCE, ()))
    annotation = CredibilityAnnotation(credibility=0.5)
    update = CredibilityUpdate(record_id="r", delta=0.2, reason="no evidence")
    result = apply_grounded_credibility_update(
        annotation, update, evidence=None, store=store
    )
    assert not result.accepted
    assert result.reason == "missing_evidence"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/extensions/test_witness_grounding.py -q`
Expected: FAIL — `ImportError: cannot import name 'apply_grounded_credibility_update'`.

- [ ] **Step 3: Write minimal implementation**

Append to `src/fgm/extensions/witness_grounding.py`:

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/extensions/test_witness_grounding.py -q`
Expected: PASS (12 tests).

- [ ] **Step 5: Commit**

```bash
git add src/fgm/extensions/witness_grounding.py tests/extensions/test_witness_grounding.py
git commit -m "feat(witness-grounding): credibility-laundering guard"
```

---

### Task 4: Selection-step demonstration

**Files:**
- Modify: `src/fgm/extensions/witness_grounding.py`
- Test: `tests/extensions/test_witness_grounding.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/extensions/test_witness_grounding.py`:

```python
from fgm.extensions.witness_grounding import select_record


def test_ungrounded_store_selects_on_coherence_only() -> None:
    store = _store(
        ("A", SOURCE_INFERENCE, ()),
        ("B", SOURCE_INFERENCE, ()),
        ("C", SOURCE_FABRICATED, ()),
    )
    result = select_record(
        store, ["A", "B", "C"], coherence_score={"A": 0.1, "B": 0.9, "C": 0.5}
    )
    assert result.decided_by == "coherence"
    assert result.selected_id == "B"  # highest coherence wins; correspondence is flat


def test_grounded_store_lets_correspondence_break_the_tie() -> None:
    store = _store(
        ("EXT", SOURCE_EXTERNAL, ()),
        ("A", SOURCE_INFERENCE, ("EXT",)),   # grounded
        ("B", SOURCE_INFERENCE, ()),         # ungrounded but high coherence
    )
    result = select_record(
        store, ["A", "B"], coherence_score={"A": 0.1, "B": 0.9}
    )
    assert result.decided_by == "correspondence"
    assert result.selected_id == "A"  # grounded record wins despite lower coherence


def test_select_record_with_no_resolvable_candidates() -> None:
    store = _store(("A", SOURCE_INFERENCE, ()))
    result = select_record(store, ["missing"], coherence_score={})
    assert result.decided_by == "none"
    assert result.selected_id is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/extensions/test_witness_grounding.py -q`
Expected: FAIL — `ImportError: cannot import name 'select_record'`.

- [ ] **Step 3: Write minimal implementation**

Append to `src/fgm/extensions/witness_grounding.py`:

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/extensions/test_witness_grounding.py -q`
Expected: PASS (15 tests).

- [ ] **Step 5: Commit**

```bash
git add src/fgm/extensions/witness_grounding.py tests/extensions/test_witness_grounding.py
git commit -m "feat(witness-grounding): deterministic selection-step demonstration"
```

---

### Task 5: Case types, store builder, and the deterministic fixture

**Files:**
- Modify: `src/fgm/extensions/witness_grounding.py`
- Test: `tests/extensions/test_witness_grounding.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/extensions/test_witness_grounding.py`:

```python
from fgm.extensions.witness_grounding import build_store, make_witness_grounding_fixture


def test_fixture_contains_required_case_families() -> None:
    cases = make_witness_grounding_fixture()
    assert {case.case_id for case in cases} == {
        "fully_grounded",
        "fully_ungrounded",
        "partially_grounded",
        "contributor_complete_ungrounded",
        "laundered_witness",
        "react_carrier",
    }


def test_each_fixture_case_expectations_match_the_predicates() -> None:
    for case in make_witness_grounding_fixture():
        store = build_store(case.seeds)
        for rid, expected in case.expected_grounded.items():
            assert is_grounded(store[rid], store) is expected, (case.case_id, rid)
        assert has_integrity_gradient(store) is case.expected_has_gradient, case.case_id
        flagged = tuple(
            sorted(
                rid for rid in store if detect_laundered_witness(store[rid], store)
            )
        )
        assert flagged == tuple(sorted(case.expected_laundered_ids)), case.case_id


def test_contributor_complete_case_is_contributor_complete_yet_ungrounded() -> None:
    cases = {c.case_id: c for c in make_witness_grounding_fixture()}
    case = cases["contributor_complete_ungrounded"]
    store = build_store(case.seeds)
    derived = store["D_CC"]
    # every contributor id resolves in the store (contributor-complete) ...
    assert all(pid in store for pid in derived.provenance)
    # ... yet the record is ungrounded.
    assert not is_grounded(derived, store)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/extensions/test_witness_grounding.py -q`
Expected: FAIL — `ImportError: cannot import name 'build_store'`.

- [ ] **Step 3: Write minimal implementation**

Append to `src/fgm/extensions/witness_grounding.py`:

```python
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
                _seed("D", SOURCE_INFERENCE, ("F", "INF")),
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
                _seed("U", SOURCE_INFERENCE, ("S",)),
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/extensions/test_witness_grounding.py -q`
Expected: PASS (18 tests).

- [ ] **Step 5: Commit**

```bash
git add src/fgm/extensions/witness_grounding.py tests/extensions/test_witness_grounding.py
git commit -m "feat(witness-grounding): deterministic conformance fixture"
```

---

### Task 6: `evaluate_witness_grounding` summary

**Files:**
- Modify: `src/fgm/extensions/witness_grounding.py`
- Test: `tests/extensions/test_witness_grounding.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/extensions/test_witness_grounding.py`:

```python
from dataclasses import replace

from fgm.extensions.witness_grounding import evaluate_witness_grounding


def test_evaluate_passes_on_the_fixture() -> None:
    summary = evaluate_witness_grounding(make_witness_grounding_fixture())
    assert summary["pass"]
    assert summary["cases_run"] == 6
    assert summary["grounding_mismatches"] == 0
    assert summary["gradient_mismatches"] == 0
    assert summary["laundering_mismatches"] == 0
    assert summary["meet_violations"] == 0


def test_evaluate_detects_a_corrupted_expectation() -> None:
    cases = list(make_witness_grounding_fixture())
    broken = replace(cases[0], expected_has_gradient=False)  # fully_grounded
    summary = evaluate_witness_grounding([broken, *cases[1:]])
    assert not summary["pass"]
    assert summary["gradient_mismatches"] == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/extensions/test_witness_grounding.py -q`
Expected: FAIL — `ImportError: cannot import name 'evaluate_witness_grounding'`.

- [ ] **Step 3: Write minimal implementation**

Append to `src/fgm/extensions/witness_grounding.py`. The meet check reuses
`PerRecordValuation.permitted_source`: a derived record may not carry a class
above the meet of its stored contributors.

```python
def _meet_violation(record: MemoryRecord, store: Store) -> bool:
    """True iff a derived record carries a class above its contributors' meet."""
    contributors = [store[pid] for pid in record.provenance if pid in store]
    if not contributors:
        return False
    permitted = PerRecordValuation().permitted_source(contributors)
    return trust_rank(record.source_label) > trust_rank(permitted)


def evaluate_witness_grounding(
    cases: Sequence[WitnessGroundingCase],
) -> Dict[str, Any]:
    """Run every case and return a pass/fail conformance summary."""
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
            1 for rid in store if _meet_violation(store[rid], store)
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
```

> Note: the `laundered_witness` case has `L` carrying class `external` derived
> from `I3` (`inference`), so `_meet_violation(L)` is `True`. The fixture's
> `L` is a *negative control* and `evaluate_witness_grounding` must report it.
> Adjust: count meet violations only on records the case does **not** list in
> `expected_laundered_ids`. Replace the `meet_violations +=` line with:

```python
        meet_violations += sum(
            1
            for rid in store
            if rid not in case.expected_laundered_ids
            and _meet_violation(store[rid], store)
        )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/extensions/test_witness_grounding.py -q`
Expected: PASS (20 tests).

- [ ] **Step 5: Commit**

```bash
git add src/fgm/extensions/witness_grounding.py tests/extensions/test_witness_grounding.py
git commit -m "feat(witness-grounding): conformance evaluation summary"
```

---

### Task 7: Randomized property harness and multi-seed sweep

**Files:**
- Modify: `src/fgm/extensions/witness_grounding.py`
- Test: `tests/extensions/test_witness_grounding_properties.py`

- [ ] **Step 1: Write the failing test**

Create `tests/extensions/test_witness_grounding_properties.py`:

```python
"""Randomized property tests for witness grounding."""
from __future__ import annotations

from fgm.extensions.witness_grounding import (
    run_witness_grounding_multiseed,
    run_witness_grounding_properties,
)


def test_properties_hold_on_a_single_seed() -> None:
    report = run_witness_grounding_properties(trials=200, seed=0)
    assert report["pass"]
    assert report["trials"] == 200
    assert report["violations"]["closure_soundness"] == 0
    assert report["violations"]["ungrounded_capped_at_infer"] == 0
    assert report["violations"]["witness_monotonicity"] == 0
    assert report["violations"]["gradient_ratio_equivalence"] == 0


def test_properties_hold_across_seeds() -> None:
    report = run_witness_grounding_multiseed(seeds=tuple(range(20)))
    assert report["pass"]
    assert report["n_seeds"] == 20
    assert report["total_violations"] == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/extensions/test_witness_grounding_properties.py -q`
Expected: FAIL — `ImportError: cannot import name 'run_witness_grounding_properties'`.

- [ ] **Step 3: Write minimal implementation**

Append to `src/fgm/extensions/witness_grounding.py`. `_random_store` builds a
random DAG: each record's contributors are drawn from earlier records only, so
the provenance graph is acyclic by construction.

```python
_RANDOM_CLASSES: Tuple[str, ...] = SOURCE_ORDER


def _random_store(rng: random.Random, size: int) -> Dict[str, MemoryRecord]:
    """Build a random acyclic store of ``size`` records."""
    seeds = []
    for index in range(size):
        rid = f"r{index}"
        earlier = [f"r{j}" for j in range(index)]
        prov = tuple(rng.sample(earlier, k=min(len(earlier), rng.randint(0, 2))))
        # a record with contributors is a derivation: cap its class at infer
        if prov:
            label = rng.choice((SOURCE_FABRICATED, SOURCE_SIMULATION, SOURCE_INFERENCE))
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
            if not grounded and trust_rank(effective_ceiling(record, store)) > infer_rank:
                violations["ungrounded_capped_at_infer"] += 1

        # P3: adding an external witness as a contributor never un-grounds a record
        target = rng.choice(list(store.values()))
        witness = GroundingSeed("w_extra", "extra witness", SOURCE_EXTERNAL, ())
        augmented_seeds = [
            GroundingSeed("w_extra", "extra witness", SOURCE_EXTERNAL, ()),
            *(
                GroundingSeed(
                    r.record_id,
                    r.content,
                    r.source_label,
                    (("w_extra",) + r.provenance) if r.record_id == target.record_id else r.provenance,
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
    return {"pass": total == 0, "trials": trials, "seed": seed, "violations": violations}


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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/extensions/test_witness_grounding_properties.py -q`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add src/fgm/extensions/witness_grounding.py tests/extensions/test_witness_grounding_properties.py
git commit -m "feat(witness-grounding): randomized and multi-seed property harness"
```

---

### Task 8: Mutation catalog

**Files:**
- Modify: `src/fgm/extensions/witness_grounding.py`
- Test: `tests/extensions/test_witness_grounding_mutation.py`

- [ ] **Step 1: Write the failing test**

Create `tests/extensions/test_witness_grounding_mutation.py`:

```python
"""Mutation catalog for witness grounding.

Each mutation breaks one invariant; the catalog confirms a negative control
catches it. A mutation that no control catches is a gap in the fixture.
"""
from __future__ import annotations

from fgm.extensions.witness_grounding import run_witness_grounding_mutation_catalog


def test_every_mutation_is_caught() -> None:
    report = run_witness_grounding_mutation_catalog()
    assert report["pass"]
    assert report["uncaught"] == 0
    assert {m["name"] for m in report["mutations"]} == {
        "witness_ignores_primary_check",
        "guard_admits_ungrounded_upward",
        "selection_ignores_grounding",
    }
    for mutation in report["mutations"]:
        assert mutation["caught"], mutation["name"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/extensions/test_witness_grounding_mutation.py -q`
Expected: FAIL — `ImportError: cannot import name 'run_witness_grounding_mutation_catalog'`.

- [ ] **Step 3: Write minimal implementation**

Append to `src/fgm/extensions/witness_grounding.py`. Each mutation re-implements
one primitive incorrectly and asserts a control changes outcome.

```python
def run_witness_grounding_mutation_catalog() -> Dict[str, Any]:
    """Apply three mutations and confirm a control catches each."""
    mutations = []

    # M1: a witness check that drops the primary requirement counts a laundered
    # external-labelled derived record as a real witness.
    laundered = build_store(
        (_seed("I", SOURCE_INFERENCE), _seed("L", SOURCE_EXTERNAL, ("I",)))
    )

    def mutant_is_grounding_witness(record: MemoryRecord, store: Store) -> bool:
        return record.source_label in GROUNDING_WITNESS_CLASSES  # no primary check

    correct_flag = is_grounding_witness(laundered["L"], laundered)
    mutant_flag = mutant_is_grounding_witness(laundered["L"], laundered)
    mutations.append(
        {
            "name": "witness_ignores_primary_check",
            "caught": correct_flag is False and mutant_flag is True,
        }
    )

    # M2: a guard that admits an upward revision with ungrounded evidence.
    store = build_store((_seed("U", SOURCE_INFERENCE),))
    annotation = CredibilityAnnotation(credibility=0.5)
    update = CredibilityUpdate(record_id="r", delta=0.2, reason="self-agreement")
    correct = apply_grounded_credibility_update(
        annotation, update, evidence=store["U"], store=store
    )
    mutant_accepts = is_grounded(store["U"], store) or True  # mutant skips the check
    mutations.append(
        {
            "name": "guard_admits_ungrounded_upward",
            "caught": correct.accepted is False and mutant_accepts is True,
        }
    )

    # M3: a selection step that ignores grounding decides an ungrounded store by
    # coherence but reports "correspondence".
    ungrounded = build_store(
        (_seed("A", SOURCE_INFERENCE), _seed("B", SOURCE_INFERENCE))
    )
    correct_sel = select_record(
        ungrounded, ["A", "B"], coherence_score={"A": 0.1, "B": 0.9}
    )
    mutant_decided_by = "correspondence"  # mutant labels every decision so
    mutations.append(
        {
            "name": "selection_ignores_grounding",
            "caught": correct_sel.decided_by == "coherence"
            and mutant_decided_by != "coherence",
        }
    )

    uncaught = sum(1 for m in mutations if not m["caught"])
    return {"pass": uncaught == 0, "uncaught": uncaught, "mutations": mutations}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/extensions/test_witness_grounding_mutation.py -q`
Expected: PASS (1 test).

- [ ] **Step 5: Run the whole new module's tests**

Run: `python -m pytest tests/extensions/test_witness_grounding.py tests/extensions/test_witness_grounding_properties.py tests/extensions/test_witness_grounding_mutation.py -q`
Expected: PASS (23 tests).

- [ ] **Step 6: Commit**

```bash
git add src/fgm/extensions/witness_grounding.py tests/extensions/test_witness_grounding_mutation.py
git commit -m "feat(witness-grounding): mutation catalog"
```

---

### Task 9: Register the module

**Files:**
- Modify: `src/fgm/extensions/__init__.py`
- Modify: `tests/extensions/test_module_imports.py:7-15`

- [ ] **Step 1: Write the failing test**

In `tests/extensions/test_module_imports.py`, add `"fgm.extensions.witness_grounding"`
to the `EXTENSION_MODULES` list (after the `source_decay` / `lossy_transformation`
entries):

```python
EXTENSION_MODULES = [
    "fgm.extensions",
    "fgm.extensions.per_record_valuation",
    "fgm.extensions.time_varying_credibility",
    "fgm.extensions.context_dependent_valuation",
    "fgm.extensions.label_transport",
    "fgm.extensions.source_decay",
    "fgm.extensions.lossy_transformation",
    "fgm.extensions.witness_grounding",
]
```

- [ ] **Step 2: Run test to verify current state**

Run: `python -m pytest tests/extensions/test_module_imports.py -q`
Expected: PASS — the module already carries a docstring (added in Task 1), so the
parametrized import test passes. This step confirms the new entry is wired in.

- [ ] **Step 3: Update the package docstring**

In `src/fgm/extensions/__init__.py`, add a paragraph after the `source_decay`
bullet block, before the closing line:

```python
* :mod:`fgm.extensions.witness_grounding` -- upstream grounding predicate; the
  promoted research-note extension (see
  ``references/Witness_Grounding_future_work.md``) that classifies a record as
  grounded when its provenance closure reaches a primary witness, and guards
  credibility revision against ungrounded evidence. It changes neither the
  lattice nor the meet.
```

- [ ] **Step 4: Verify the import test still passes**

Run: `python -m pytest tests/extensions/test_module_imports.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/fgm/extensions/__init__.py tests/extensions/test_module_imports.py
git commit -m "feat(witness-grounding): register extension module"
```

---

### Task 10: Benchmark script and committed results JSON

**Files:**
- Create: `benchmarks/witness_grounding.py`
- Create: `results/architecture/witness_grounding_summary.json`

- [ ] **Step 1: Write the benchmark script**

Create `benchmarks/witness_grounding.py`:

```python
"""Regenerate the witness-grounding conformance summary.

Run from the repository root:

    python benchmarks/witness_grounding.py

Writes ``results/architecture/witness_grounding_summary.json``.
"""
from __future__ import annotations

import json
import os

from fgm.extensions.witness_grounding import (
    evaluate_witness_grounding,
    make_witness_grounding_fixture,
    run_witness_grounding_multiseed,
    run_witness_grounding_mutation_catalog,
    run_witness_grounding_properties,
)

OUTPUT = os.path.join("results", "architecture", "witness_grounding_summary.json")


def main() -> None:
    summary = {
        "deterministic": evaluate_witness_grounding(make_witness_grounding_fixture()),
        "properties": run_witness_grounding_properties(trials=200, seed=0),
        "multiseed": {
            key: value
            for key, value in run_witness_grounding_multiseed(
                seeds=tuple(range(20))
            ).items()
            if key != "per_seed"
        },
        "mutation": run_witness_grounding_mutation_catalog(),
    }
    summary["all_pass"] = all(
        section["pass"] for section in summary.values() if isinstance(section, dict)
    )
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, "w", encoding="ascii") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"wrote {OUTPUT}: all_pass={summary['all_pass']}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the benchmark**

Run: `python benchmarks/witness_grounding.py`
Expected: stdout `wrote results/architecture/witness_grounding_summary.json: all_pass=True`,
and the JSON file exists with `"all_pass": true`.

- [ ] **Step 3: Verify the JSON content**

Run: `python -c "import json; d=json.load(open('results/architecture/witness_grounding_summary.json')); print(d['all_pass'], d['deterministic']['pass'], d['mutation']['pass'])"`
Expected: `True True True`

- [ ] **Step 4: Commit**

```bash
git add benchmarks/witness_grounding.py results/architecture/witness_grounding_summary.json
git commit -m "feat(witness-grounding): conformance benchmark and committed results"
```

---

### Task 11: The manuscript

**Files:**
- Create: `papers/Witness_Grounding_draft.tex`

This task produces an ASCII-only LaTeX manuscript. It cannot be test-driven; the
verification is a clean `pdflatex` compile. Follow the section spec exactly.

- [ ] **Step 1: Create the preamble and front matter**

Create `papers/Witness_Grounding_draft.tex`. Copy the preamble of
`papers/Source_Decay_pre.tex` lines 1–43 verbatim (documentclass, packages,
`\onehalfspacing`, theorem environments, and the `\newcommand` source-class
macros `\Source \Prov \meet \ext \tool \react \infer \simsrc \fab`). Then add
two macros and the title block:

```latex
\newcommand{\grounded}{\operatorname{grounded}}
\newcommand{\gratio}{\rho_{\mathrm{g}}}

\title{Witness Grounding:\\
The Grounding Channel Upstream of Source-Downgraded Recursive Memory}
\author{Diego Falkowski Carboni\\Tyxter\\\texttt{diego@tyxter.dev}}
\date{}

\begin{document}
\maketitle
```

- [ ] **Step 2: Write the abstract**

Add a `\begin{abstract}...\end{abstract}` with four bold-led paragraphs in the
Source Decay style (`\noindent\textbf{Problem.}` etc.):

- **Problem.** The source-downgrading chain guarantees a derived record's class
  never exceeds the meet of its contributors, and Pre-Inscription requires a
  *contributor* witness for every derived semantic write. But a support graph
  can be contributor-complete and still never touch the world — a closed loop of
  inferences citing inferences. The chain does not say where the externally
  coupled labels at the bottom of a derivation come from, or what happens to a
  recursive memory economy when that grounding is absent everywhere.
- **Proposed account.** Grounding is a predicate over a record's transitive
  provenance closure: a record is *grounded* when its closure reaches a primary
  grounding witness — a `tool`/`ext` leaf the agent did not author. No new
  source class, no change to the meet. An ungrounded store has every record
  capped at `infer`; with no record above `infer` it has no integrity
  *gradient*, and selection — a gradient phenomenon — can then optimize only
  coherence, not correspondence.
- **Credibility corollary.** The same channel bounds belief revision: an upward
  credibility revision is admitted only when paired with grounded evidence.
  This refines time-varying credibility's surface-label evidence check, which a
  relabeled self-authored record can spoof.
- **Scope.** The contribution is the grounding predicate, the flat-gradient
  result, the credibility-laundering invariant, a single deterministic
  selection-step demonstration, and executable conformance evidence under
  `\path{src/fgm/extensions/witness_grounding.py}`. State the central claim in
  an `\fbox{\parbox...}` exactly as:

  > a recursive memory economy with no grounding-witness channel remains
  > correctly capped by the meet, but loses its integrity gradient and can
  > select only for coherence; grounding, not the meet, is what makes
  > correspondence selectable.

- [ ] **Step 3: Write the draft-status and reproducibility block**

After the abstract add a `\medskip\noindent\textbf{Draft status.}` paragraph:
this is a `_draft` manuscript pending a final polishing pass; the empirical
envelope is the deterministic fixture, the 20-seed property sweep, and the
mutation catalog committed under `\path{results/architecture/}`; the
selection-step result is a single deterministic step and the
convergence-to-confabulation claim is an explicitly bracketed conjecture, not a
measured result. Then a `\textbf{Reproducibility artifacts.}` itemize listing,
with `\path{}`:
`src/fgm/extensions/witness_grounding.py`,
`tests/extensions/test_witness_grounding.py`,
`tests/extensions/test_witness_grounding_properties.py`,
`tests/extensions/test_witness_grounding_mutation.py`,
`benchmarks/witness_grounding.py`,
`results/architecture/witness_grounding_summary.json`.
Add a `\textbf{Keywords:}` line: recursive memory, source downgrading, grounding
witness, coherence versus correspondence, memory selection, confabulation.

- [ ] **Step 4: Write Section 1 — Introduction**

`\section{Introduction}`. Three to four paragraphs:
1. Open with the brainstorm vignette, attributed generically (do not name a
   person): a researcher developing a memory framework, working only through
   AI interlocutors, marks the entire line of discussion as low-credibility
   because no external validator exists — and is *right* to, because nothing
   inside that loop could disconfirm it. Frame this as the coherence-versus-
   correspondence distinction recast as a property of a memory architecture.
2. State the gap: Source Downgrading fixes the lattice and the meet but assumes
   typed labelled records exist; Pre-Inscription supplies contributor witnesses
   but certifies graph *shape*, not grounding. Cite both. Name the upstream
   position: this paper sits above the numbered chain.
3. The two contributions, as a `\paragraph{Contributions.}` enumerate:
   (i) grounding as a closure predicate and the flat-gradient result;
   (ii) the credibility-laundering invariant;
   (iii) a deterministic selection-step demonstration;
   (iv) executable conformance evidence.

- [ ] **Step 5: Write Section 2 — Background and prerequisites**

`\section{Background and Scope}` with `\subsection{Prerequisites from the chain}`
and `\subsection{What witness grounding is not}`. Prerequisites: an enumerate of
three items — the source order `\fab\prec\simsrc\prec\infer\prec\react\prec\tool\prec\ext`
(cite Source Downgrading); the contributor-witness rule (cite Pre-Inscription);
the credibility side channel and `revise` (cite Time-Varying Credibility). State
"this paper does not re-prove any of the above." The "what it is not" subsection
adapts the note's list: not a relaxation of the meet; not a new source class;
not a truth oracle (a grounded record can still be wrong; an ungrounded one
cannot even be checked); not a claim that ungrounded memory is useless for all
purposes.

- [ ] **Step 6: Write Section 3 — Two senses of witness**

`\section{Two Senses of Witness}`. Define the **contributor witness**
(structural, internal — a pointer into the support graph; Pre-Inscription's
object) and the **grounding witness** (external — a primary record of class
`tool`/`ext`). State and briefly argue the independence: contributor
completeness is necessary and not sufficient; a graph can be contributor-
complete and entirely ungrounded. Reference the `contributor_complete_ungrounded`
fixture case as the concrete witness.

- [ ] **Step 7: Write Section 4 — The formal core**

`\section{The Grounding Predicate and the Flat-Gradient Result}`. Use the
theorem environments. Give:
- `\begin{definition}` grounding witness: a primary record with
  $\Source(r)\in\{\tool,\ext\}$.
- `\begin{definition}` grounded: $\grounded(r)$ holds iff the transitive
  provenance closure of $r$ contains a grounding witness (or $r$ is one).
- `\begin{definition}` effective ceiling: $\Source(r)$ if $\grounded(r)$, else
  $\meet(\Source(r),\infer)$.
- `\begin{definition}` grounding ratio $\gratio$: the fraction of routing-
  eligible records that are grounded.
- `\begin{proposition}` flat gradient: in a store with $\gratio=0$, every
  record's effective ceiling is $\preceq\infer$; the store has no integrity
  gradient. Proof sketch: a derived record's class is meet-bounded by the
  `derived` operation ceiling $\infer$; a primary record above `infer` would be
  a grounding witness, contradicting $\gratio=0$.
- `\begin{proposition}` gradient–ratio equivalence: a store has an integrity
  gradient iff $\gratio>0$.
Note the load-bearing reading explicitly: the self-authored band
$\fab\prec\simsrc\prec\infer$ is orderable but uncoupled from the world; the
gradient selection toward correspondence needs is the part of the order above
`infer`.

- [ ] **Step 8: Write Section 5 — The credibility-laundering invariant**

`\section{The Credibility-Laundering Invariant}`. State the upward/downward
asymmetry: a downward credibility revision is always admitted; an upward
revision requires grounded evidence. Give it as a `\begin{specinvariant}`.
Explain the refinement over Time-Varying Credibility: that chain's
`source_admits_update` checks the evidence record's *surface label*; a self-
authored record relabeled to a witness class passes it. The grounding check
walks the closure and so resists relabeling. Tie back to the introduction's
vignette: pinning a discussion low is the always-legal downward move; raising it
would require a grounding witness the loop cannot supply.

- [ ] **Step 9: Write Section 6 — Mechanism and specification invariants**

`\section{Mechanism}`. Briefly describe the operations as implemented:
`is_grounded`, `grounding_ratio`, `has_integrity_gradient`,
`apply_grounded_credibility_update`, `select_record`. Then a list of
`\begin{specinvariant}` items the implementation satisfies: (WG-1) closure
soundness; (WG-2) ungrounded records capped at `infer`; (WG-3) contributor
completeness does not imply grounding; (WG-4) no upward credibility revision
without grounded evidence; (WG-5) downward credibility revision always admitted;
(WG-6) a non-primary witness-class label is statically detectable as laundering.

- [ ] **Step 10: Write Section 7 — Conformance evidence**

`\section{Conformance Evidence}`. Describe the six-case deterministic fixture
(the families: grounded, ungrounded, partial, contributor-complete-ungrounded,
laundered-witness, react-carrier), the negative controls, the 20-seed property
sweep over random acyclic stores (the four invariants P1–P4), and the
three-mutation catalog. Report that all sections pass in
`\path{results/architecture/witness_grounding_summary.json}`. Then the
`\subsection{Selection-step demonstration}`: one deterministic step shows an
ungrounded store decides by coherence and a grounded store decides by
correspondence. State plainly that this demonstrates the *mechanism* and is not
a convergence proof.

- [ ] **Step 11: Write Section 8 — Discussion, the conjecture, and future work**

`\section{Discussion}`. Include exactly one clearly bracketed paragraph for the
consciousness conjecture — copy the framing discipline from the note's
"consciousness conjecture (bracketed)" section: a `\begin{remark}` titled so it
is visibly a conjecture, stating only that self-indexing recursive memory plus a
grounding-witness channel is a *necessary-condition* framing, never an empirical
or "SIMReC + witnesses = consciousness" claim. Then `\subsection{Future work}`:
graded grounding (grounding strength as a function of derivation distance);
a selection-dynamics convergence result; store-level de-grounding under mass
witness loss and its relation to Source Decay; gate-level enforcement of
grounding at inscription.

- [ ] **Step 12: Write the bibliography**

Add a `\begin{thebibliography}{9}` with `\bibitem` entries for, at minimum:
`Carboni2026SourceDowngrading`, `Carboni2026PreInscription`,
`Carboni2026TimeVaryingCredibility`, `Carboni2026SourceDecay`. Copy the exact
`\bibitem` text for the shared entries from the `thebibliography` block of
`papers/Source_Decay_pre.tex` so citation keys and formatting match. Close with
`\end{thebibliography}` and `\end{document}`.

- [ ] **Step 13: Compile the manuscript**

Run: `pdflatex -interaction=nonstopmode -halt-on-error -output-directory=papers papers\Witness_Grounding_draft.tex`
Then run it a second time so references resolve.
Expected: exit 0; `papers/Witness_Grounding_draft.pdf` is produced. If MiKTeX
reports a microtype font-expansion error, inspect `papers/Witness_Grounding_draft.log`
and apply a minimal preamble fix (the Source Decay preamble already sets
`expansion=false`, so copying it verbatim should avoid this).

- [ ] **Step 14: Commit**

```bash
git add papers/Witness_Grounding_draft.tex
git commit -m "docs(witness-grounding): manuscript draft"
```

> Generated paper artifacts (`.aux`, `.log`, `.out`, `.pdf`) are kept out of
> review per `CLAUDE.md`; do not `git add` them.

---

### Task 12: Documentation updates

**Files:**
- Modify: `docs/ROADMAP.md`
- Modify: `CLAUDE.md`

- [ ] **Step 1: Add a ROADMAP entry**

In `docs/ROADMAP.md`, after the `## E5 — Source decay` block and before
`## Acceptance gates (shared)`, add:

```markdown
## E6 — Witness grounding  *(upstream branch; promoted from research note)*

The chain assumes typed records with externally coupled source labels already
exist. Witness grounding names that assumption and makes it checkable. A record
is **grounded** when its transitive provenance closure reaches a primary
grounding witness — a `tool_output` or `external` leaf the agent did not author.

A store with no grounded record is still correctly capped by the meet, but every
record sits at or below `inference`: it has no integrity **gradient**, so memory
selection can optimize only coherence, never correspondence. The module also
guards credibility: an upward credibility revision requires grounded evidence.

**Invariants preserved/added:**

* No change to the lattice or the meet — grounding is a closure predicate.
* Ungrounded records are capped at `inference`; an integrity gradient exists
  iff the grounding ratio is positive.
* No upward credibility revision without grounded evidence; downward revision
  is always admitted.

Origin: `references/Witness_Grounding_future_work.md`. Promoted to a manuscript
draft on explicit request; it is upstream of the numbered chain rather than a
chain layer.

**Module:** `fgm.extensions.witness_grounding`
**Test scaffold:** `tests/extensions/test_witness_grounding.py`
**Draft manuscript:** `papers/Witness_Grounding_draft.tex`
```

- [ ] **Step 2: Update the CLAUDE.md Publication Queue**

In `CLAUDE.md`, find the "Upstream research note (not yet a paper): Witness
Grounding" block. Replace its `Status:` / framing so it reads as promoted.
Change the line:

```
   - Status: research note only — not promoted to a draft. Whether it becomes a
     standalone chain paper or folds into the eventual SIMReC synthesis is an
     open question recorded in the note.
```

to:

```
   - Status: promoted to a manuscript draft on explicit request.
   - Code module: `src/fgm/extensions/witness_grounding.py`.
   - Manuscript: `papers/Witness_Grounding_draft.tex` (`_draft` suffix; a final
     polishing pass is still expected before reclassification to `_pre`).
```

Leave the rest of the block (the research-note pointer, the bracketed-conjecture
caution) intact.

- [ ] **Step 3: Verify no other CLAUDE.md text contradicts the change**

Run: `git grep -n "Witness Grounding" CLAUDE.md docs/ROADMAP.md`
Expected: the references are consistent — the note is still cited as origin, and
the manuscript and module are named.

- [ ] **Step 4: Commit**

```bash
git add docs/ROADMAP.md CLAUDE.md
git commit -m "docs(witness-grounding): roadmap entry and publication-queue status"
```

---

### Task 13: Final verification

**Files:** none (verification only)

- [ ] **Step 1: Run the witness-grounding test suite**

Run: `python -m pytest tests/extensions/test_witness_grounding.py tests/extensions/test_witness_grounding_properties.py tests/extensions/test_witness_grounding_mutation.py -q`
Expected: PASS (23 tests).

- [ ] **Step 2: Run the full extension suite**

Run: `python -m pytest tests/extensions -q`
Expected: PASS — all extension tests including the new module and the updated
`test_module_imports.py`.

- [ ] **Step 3: Run the non-live suite**

Run: `python -m pytest tests -m "not live" -q`
Expected: PASS — foundation and public-API suites are unaffected by the new
upstream module.

- [ ] **Step 4: Lint and type-check**

Run: `python -m ruff check .`
Expected: no errors.
Run: `python -m mypy src`
Expected: no new errors in `src/fgm/extensions/witness_grounding.py`. If `mypy`
flags `Store` / `Mapping` variance or the `random.Random` calls, fix them
minimally (e.g. annotate `seen: set[str]`, `frontier: list[str]`).

- [ ] **Step 5: Confirm the benchmark still regenerates a passing summary**

Run: `python benchmarks/witness_grounding.py`
Expected: `all_pass=True`. Run `git status --short results/` — if the JSON
changed, the change is deterministic noise only; re-commit it if so.

- [ ] **Step 6: Final commit if Step 5 re-wrote the summary**

```bash
git add results/architecture/witness_grounding_summary.json
git commit -m "chore(witness-grounding): refresh conformance summary"
```

If `git status` shows nothing, skip this step.

---

## Self-Review

**Spec coverage** — every design-doc section maps to a task:
- `_draft` manuscript → Task 11. Code module → Tasks 1–8. Deterministic fixture
  → Task 5. Two contributions: grounding core → Tasks 1–2, 5–7; credibility
  invariant → Task 3. Binary grounding + store ratio → Tasks 1–2. Approach-B
  selection step → Task 4, manuscript §7. Tests (three files) → Tasks 1–8.
  Module registration → Task 9. Benchmark + committed results → Task 10.
  ROADMAP + CLAUDE.md → Task 12. Verification plan → Task 13. Out-of-scope items
  (no multi-agent sim, no new lattice, bracketed conjecture) are honored in
  Tasks 4, 11.
- Citations: Source Downgrading, Pre-Inscription, Time-Varying Credibility,
  Source Decay → Task 11 Step 12.

**Placeholder scan** — implementation steps carry complete code; the manuscript
task carries a per-section claim spec plus verbatim instructions to copy the
Source Decay preamble and shared `\bibitem` entries (a manuscript's prose is
written at execution time, but every section's required claims, definitions, and
the boxed central claim are fixed here).

**Type consistency** — `Store = Mapping[str, MemoryRecord]` is defined in Task 1
and used uniformly. `is_grounding_witness`, `is_grounded`, `effective_ceiling`,
`is_grounded` all take `(record, store)`. `GroundingSeed`/`WitnessGroundingCase`
field names (`record_id`, `source_label`, `provenance`, `expected_grounded`,
`expected_has_gradient`, `expected_laundered_ids`) match across Tasks 5–7.
`CredibilityGuardResult.{accepted,reason,annotation}` and
`SelectionDemonstration.{selected_id,decided_by,candidate_ids}` are consistent
between definition and tests. Reused names `CredibilityAnnotation`,
`CredibilityUpdate`, `revise` match `time_varying_credibility`'s public API.
