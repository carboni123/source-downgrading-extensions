# Roadmap

This roadmap is derived directly from Section *Future Work* of Carboni
(2026), *Source Downgrading: An Inscription-Integrity Invariant for Derived
Memory Records*. The paper fixes the trust ordering globally and assigns a
single rank per source class. That is a **methodological choice**: it
isolates the inscription invariant — derived trust cannot exceed input
trust, with `infer` as the upper bound — and lets it be validated before
further degrees of freedom are introduced. The four extensions below are
ordered by increasing departure from the static lattice. Each preserves
the integrity-meet rule of §5 and only enriches the valuation it operates
on.

## Stated order of work (paper §Future Work)

> The static-lattice invariant has now been validated on the deterministic
> conformance fixture, the embedding-noise sweep, and the 139-session
> adversarial-reload benchmark. The next step is the per-record valuation
> extension on a synthetic fixture with known sensor reliabilities,
> followed by explicit time-varying credibility and confidence layers.
> Context-dependent ordering and signed cross-agent transport are
> downstream of both. Each step preserves the meet rule of §5; the
> foundation is what makes the rest expressible.

## E1 — Per-record trust valuation  *(next, paper §Future Work 1)*

Lift trust from a per-class rank to a per-record valuation
`tau : R -> [0,1]` subject to a **class-consistency constraint**: the
score for any record of class `c` must fall within an interval
`[tau-_c, tau+_c]` such that the class intervals respect the lattice
ordering of §3.

Inscription rule under per-record valuation:

```
tau(Inscribe(derived))  <=  min(tau(r_1), ..., tau(r_n),  tau+_infer)
```

Collapses to the present rule when intervals degenerate to points.
Captures within-class variance — two *ext* records from sensors of
different known reliability, two *tool* outputs from a calibrated and an
uncalibrated tool — without disturbing the lattice itself.

**Validation target:** synthetic fixture with **known sensor reliabilities**
so the ceiling `tau+_c` and the inter-record gap inside a class are both
ground-truthed.

**Module:** `fgm.extensions.per_record_valuation`
**Test scaffold:** `tests/extensions/test_per_record_valuation.py`

## E2 — Time-varying credibility  *(paper §Future Work 3)*

Belief revision can retract or update a record's content when evidence
arrives, but it should not rewrite **how the record was produced**.

* A discredited *ext* observation stays *ext* in class but acquires lower
  credibility.
* A confirmed *infer* record stays *infer* but carries an annotated
  confirmation count or higher credibility that routing consults
  **separately**.

This separates two quantities the foundation intentionally keeps apart:
**provenance integrity** (monotone, never promoted by derivation) and
**current credibility** (time-varying, revised by evidence). The meet
rule operates on source labels; credibility is a side channel.

**Module:** `fgm.extensions.time_varying_credibility`

## E3 — Context-dependent valuation  *(paper §Future Work 2)*

Generalize `tau` to `tau(r, ctx)` where context is task-, role-, or
query-conditioned. The active policy supplies the ordering rather than
hard-coding it. A simulation-running planner may treat *sim* as
near-evidence; a perception agent treats it as near-fabrication.

**Invariants preserved:**

* Every derivation is capped under whatever order is active when the
  derivation is inscribed.
* Context transitions are explicit.
* The meet operates on `(class, tau)` pairs in a context fixed at
  inscription time; only the valuation surface is context-relative.

**Module:** `fgm.extensions.context_dependent_valuation`

## E4 — Label transport and cross-agent provenance  *(paper §Future Work 4)*

The inscription rule presupposes labeled inputs. Closing the
**cross-agent transport gap** is what makes that presupposition robust in
multi-agent deployments. Concretely:

* Signed provenance envelopes that survive serialization.
* Verified import policies — what an agent accepts as labeled, and how it
  re-labels what it cannot verify.
* Translation rules when class taxonomies differ across agents.

**Module:** `fgm.extensions.label_transport`

## E5 — Source decay  *(parallel branch; promoted from research note)*

The four extensions above hold the `source` field still and enrich the
valuation around it. Source decay adds the one operation that **moves**
the source field — but only downward, and only under witness loss.

When a record's inscription witness can no longer be verified (an
attestation expires, an archive is lost, a provenance closure is
corrupted), the record is not deleted. Its content and credibility
persist; only the class it may route as is demoted. Source downgrading
governs the integrity meet at *derivation* time; source decay governs a
second meet at *witness-loss* time. Both are downward-only.

**Invariants preserved/added:**

* Downward-only source movement — decay never raises a class.
* Credibility persistence — decay carries `chi`, it does not revise it.
* Provenance extension, decay-event integrity (anchored append-only decay
  log), and witness-loss justification.

Origin: `references/Source_Decay_future_work.md`. Promoted to a preprint draft on
explicit request; it is the witness-loss counterpart of source
downgrading rather than a fifth chain layer.

**Module:** `fgm.extensions.source_decay`
**Test scaffold:** `tests/extensions/test_source_decay.py`
**Preprint draft:** `papers/Source_Decay_pre.tex`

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

## Acceptance gates (shared)

Every extension lands with:

1. A synthetic fixture with explicit ground truth.
2. A test that confirms the meet rule of the foundation still holds
   under the extension's enriched valuation.
3. A short README in the extension's module docstring naming what the
   extension does **and** what it does not do.

The meet rule of the foundation is the non-negotiable invariant. If an
extension cannot be expressed without breaking it, the extension is
wrong, not the rule.
