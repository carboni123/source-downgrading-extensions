# Design: Promote Witness Grounding to a Paper Draft

**Date:** 2026-05-19
**Status:** validated design, ready for implementation planning
**Topic:** Promote the Witness Grounding research note to a manuscript draft with a
code module and a deterministic conformance fixture.

## Context

`references/Witness_Grounding_future_work.md` is currently a research note, not a
paper draft. Its open question #7 asks whether it should become a standalone
chain paper or fold into the eventual SIMReC synthesis. The user has resolved
that: promote it to a standalone draft.

The note's thesis: without a grounding-witness channel, a recursive memory
economy still runs memory selection, but its only selectable objective is
coherence; it converges on a self-consistent confabulation. The note shows this
has a formal shadow already latent in the foundation's source order
`fab < sim < infer < react < tool < ext` — the cut between self-authored
`{fab, sim, infer}` and witness-coupled `{react, tool, ext}` runs at the
`infer`/`react` boundary, and `infer` is the ceiling of any purely self-authored
support graph.

A second idea, drawn from `references/grok_brainstorm.txt`, is folded into the
paper: the brainstorm shows a real user pinning an AI-mediated discussion to low
credibility because no external validator exists. That is a live instance of a
missing invariant — credibility cannot be revised upward without a
grounding-witness-backed evidence event.

## Goal

Produce three artifacts that promote Witness Grounding from note to draft:

1. A manuscript `papers/Witness_Grounding_draft.tex`.
2. A code module `src/fgm/extensions/witness_grounding.py`.
3. A deterministic conformance fixture and tests under `tests/extensions/`.

Plus doc updates: a `docs/ROADMAP.md` entry and a status change in `CLAUDE.md`.

## Validated Decisions

| Decision | Choice |
|---|---|
| Deliverable | `_draft` manuscript + deterministic fixture + code module (Source Decay template) |
| Contribution set | Two: (a) the core grounding argument, (b) the credibility-laundering invariant |
| Definition of `grounded` | Binary per record; store health is a scalar grounding ratio |
| Fixture scope | **Approach B**: static conformance + one deterministic selection-step demonstration |

The convergence-to-confabulation claim stays an explicitly bracketed conjecture.
The selection-step demonstration illustrates the mechanism (coherence is all
that is selectable on an ungrounded store) without claiming asymptotic
convergence.

## The Two Contributions

### Contribution A — grounding as a provenance-closure property

No new lattice, no new source class. Grounding is a predicate over a record's
transitive provenance closure.

- **Grounding witness.** A primary record whose source class is `tool` or `ext`
  — a directly witnessed observation the agent did not author. `react`
  (reactivation) is not itself a grounding witness; a `react` record is grounded
  transitively, through the closure of the record it reactivates. Reactivation
  never *creates* grounding.
- **`grounded(r)`.** True iff the transitive provenance closure of `r` contains
  at least one grounding witness. Binary.
- **Flat-gradient theorem.** In an ungrounded store every record's closure lies
  entirely within `{fab, sim, infer}`, so the meet caps every record at `infer`.
  All records share a ceiling, so the store has no integrity *gradient*.
  Selection is a gradient phenomenon; an ungrounded store is correctly capped
  and non-amplifying (the meet still holds) but worthless for
  correspondence-directed selection.
- **Grounding ratio.** Store health metric: the fraction of routing-eligible
  records whose closure reaches a grounding witness.

The note distinguishes this from the Pre-Inscription paper's *contributor*
witness (structural, internal, a pointer into the support graph). The key
fixture case proves the two are independent: a closure can be
contributor-complete and entirely ungrounded.

### Contribution B — the credibility-laundering invariant

Bridges Witness Grounding to Time-Varying Credibility.

- An **upward** credibility (`chi`) revision must be paired with an evidence
  event whose evidence record is grounded. An upward revision backed by
  self-authored evidence (evidence record closure capped at `infer`) is
  rejected or quarantined — never applied.
- A **downward** credibility revision is always permitted. Lowering credibility
  is the conservative direction, mirroring source-downgrading's downward-only
  freedom. The brainstorm user pinning a discussion *low* is the correct,
  always-legal move.
- This does not touch source labels. Credibility remains a separate revisable
  side channel; the invariant constrains only what evidence may *raise* it.

## Manuscript — `papers/Witness_Grounding_draft.tex`

- **Style:** the Source Decay preprint (`papers/Source_Decay_pre.tex`) is the
  template — specification-invariant framing, `thebibliography`, `\path{...}`
  for repo paths, ASCII-only source.
- **Suffix:** `_draft` — a final polishing pass is expected. The fixture is
  deterministic-plus-randomized only; there is no adversarial-reload benchmark
  like the foundation paper's, so the manuscript carries an explicit
  draft-status note about the empirical scope.
- **Section plan:**
  1. Abstract.
  2. Introduction — opens with the brainstorm vignette (a real user marking an
     AI-mediated discussion low-credibility for lack of an external validator);
     frames coherence-vs-correspondence as a property of a memory architecture.
  3. Prerequisites from the chain — Source Downgrading (lattice + meet),
     Pre-Inscription (contributor witness, the grounding-witness boundary-
     condition Assumption), Time-Varying Credibility (credibility side channel).
     States the upstream position explicitly. Does not re-derive these contracts.
  4. Two senses of witness — contributor vs grounding; independence;
     contributor-completeness is necessary, not sufficient.
  5. The formal core — `grounded` predicate, the flat-gradient theorem, the
     grounding ratio.
  6. The credibility-laundering invariant — the upward/downward asymmetry; the
     bridge to Time-Varying Credibility.
  7. Mechanism — the predicates and the guarded credibility-update operation, in
     the specification-invariant style.
  8. Conformance — deterministic fixture results, negative controls, mutation
     probes, and the Approach-B selection-step demonstration.
  9. What this is not — carries over the note's "What this is not" list, then the
     consciousness conjecture as exactly one clearly bracketed paragraph,
     necessary-condition framing only.
  10. Future work — graded grounding (note open q#1), a full selection-dynamics
      convergence result (q#4), store-level de-grounding under mass witness loss
      (q#5), gate-level enforcement (q#3).
  11. `thebibliography`.
- **Citations:** Source Downgrading (foundation), Pre-Inscription (anchor),
  Time-Varying Credibility (credibility channel), Source Decay (sibling —
  witness loss). The research note remains the cited origin.

## Code module — `src/fgm/extensions/witness_grounding.py`

Built on `fgm.core` (record types, source order) and reusing the credibility
update-event machinery from `fgm.extensions.time_varying_credibility` rather
than reinventing it. Follows the `source_decay.py` shape.

**Predicates and metrics:**
- `is_grounding_witness(record) -> bool` — primary record of class `tool`/`ext`.
- `provenance_closure(record, store)` — transitive closure walk (reuse an `fgm`
  helper if one exists; otherwise a local walk). Handles `react` transitivity.
- `is_grounded(record, store) -> bool` — closure reaches a grounding witness.
- `grounding_ratio(store, routing_eligible_only=True) -> float`.
- `has_integrity_gradient(store) -> bool` and a supporting function reporting the
  distinct source-class ceilings present — the flat-gradient checker.

**Credibility guard:**
- `apply_credibility_update(record, event, store) -> CredibilityGuardResult` —
  wraps a Time-Varying Credibility update; rejects an upward revision whose
  evidence record is ungrounded; always permits a downward revision.

**Selection-step demonstration (Approach B):**
- `select_record(store, selection_rule) -> SelectionDemonstration` — one
  deterministic selection step; reports whether the choice was forced by
  coherence alone or whether correspondence broke a tie.

**Conformance entry points (mirroring `source_decay.py`):**
- `proposed_grounding_policy()` — routing-eligibility definition and selection-
  rule parameters, if any are needed.
- `evaluate_witness_grounding(cases) -> Dict`.
- `run_witness_grounding_properties(trials, seed) -> Dict`.
- `run_witness_grounding_multiseed(...) -> Dict`.
- `run_witness_grounding_mutation_catalog() -> Dict`.
- `make_witness_grounding_fixture() -> Tuple[WitnessGroundingCase, ...]`.

**Dataclasses:** `WitnessGroundingCase`, `GroundingAudit`, `CredibilityGuardResult`,
`SelectionDemonstration` — all frozen, matching the existing extensions.

The module is registered in `src/fgm/extensions/__init__.py`'s docstring as a
parallel-branch / upstream extension (it is not a numbered chain item).

## Fixture and tests

Tests under `tests/extensions/`, three files matching the existing pattern:
- `test_witness_grounding.py` — deterministic conformance.
- `test_witness_grounding_properties.py` — randomized / multi-seed properties.
- `test_witness_grounding_mutation.py` — mutation catalog; every invariant must
  fail under the corresponding mutation.

`test_module_imports.py` is extended to import the new module.

**Fixture case families:**
- Fully grounded — closure reaches a `tool`/`ext` witness.
- Fully ungrounded — closure entirely within `{fab, sim, infer}`.
- Partially grounded — a store mixing both.
- Contributor-complete-but-ungrounded — the key case; proves contributor
  completeness does not imply grounding.

**Negative controls:**
- An ungrounded closure asserting a record above `infer` — must be rejected by
  the meet.
- An upward credibility revision with self-authored evidence — must be rejected
  by the credibility guard.
- A self-authored record relabeled as a witness with no external leaf
  ("laundered grounding") — must be detected.

**Selection-step demonstration (Approach B):**
- On an ungrounded store, the deterministic selection rule's output is fully
  determined by coherence; correspondence cannot break a tie (flat gradient).
- On a grounded store, correspondence breaks the tie.

**Mutation probes:**
- Flip a witness leaf to a self-authored class — grounding ratio must drop and
  the flat-gradient property must trigger.
- Mutate the credibility guard to allow ungrounded upward revision — the
  laundering negative control must then fail.

## Out of scope / non-goals

- No multi-agent simulation, no selection-dynamics model, no LLM-in-the-loop
  work. The selection-step demonstration is a single deterministic step.
- No new source class and no change to the lattice. Grounding is a closure
  predicate over the existing order.
- No graded grounding. Binary per record; graded grounding is stated as future
  work.
- No change to the meet rule. Witness Grounding adds nothing to and removes
  nothing from writeback safety.
- No edits to `references/Source_Downgrading.tex` or the existing chain papers.
- The consciousness material stays a single bracketed conjecture paragraph;
  necessary-condition framing only, never an empirical or proven claim.

## Documentation updates

- `docs/ROADMAP.md` — add a Witness Grounding entry, positioned upstream of the
  numbered chain, in the style of the E5 parallel-branch entry.
- `CLAUDE.md` — update the Witness Grounding bullet in the Publication Queue
  from "research note only — not promoted" to "promoted to a draft," naming the
  new manuscript and module. This is a scoped status change, not a rewrite.
- `references/Witness_Grounding_future_work.md` — left intact as the cited
  origin note.

## Verification plan

- `python -m pytest tests/extensions/test_witness_grounding.py tests/extensions/test_witness_grounding_properties.py tests/extensions/test_witness_grounding_mutation.py`
- `python -m pytest tests/extensions` — full extension suite still green.
- `python -m pytest tests -m "not live"` — foundation and public-API suites
  unaffected.
- `python -m ruff check .` and `python -m mypy src` — code changes are
  substantial, so both run.
- `pdflatex -interaction=nonstopmode -halt-on-error -output-directory=papers papers\Witness_Grounding_draft.tex`
  — manuscript compiles clean.

## Acceptance gates (from `docs/ROADMAP.md`)

1. A synthetic fixture with explicit ground truth — `make_witness_grounding_fixture`.
2. A test confirming the foundation meet rule still holds under the extension —
   the negative control rejecting an ungrounded above-`infer` assertion.
3. A module docstring naming what the extension does and what it does not do.
