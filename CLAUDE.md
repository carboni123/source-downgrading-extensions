# Agent Instructions

This repository develops follow-up work to Carboni (2026), *Source Downgrading:
Trust-Bounded Writeback for Derived Memory Records*. Treat the
source-downgrading rule as the load-bearing invariant:

```text
derived trust cannot exceed input trust;
the act of derivation imposes inference as the upper bound.
```

Every code change, experiment, and paper draft must preserve that meet rule. The
extensions in this repository may enrich the valuation that the meet operates
on, but they must not promote derived records beyond their weakest support.

## Why This Work Exists

The deeper goal is to lay the missing scaffolding for a biologically inspired,
self-indexing recursive memory system. SIMReC and the Self-Indexed Mnestic Fold
Calculus describe such a system at the theoretical level, with strong supporting
evidence, but they sit on foundations that nobody has built. A self-indexing
recursive memory cannot be implemented without explicit, formal mechanisms for:

- **memory selection** — deciding which records survive inscription and which
  records can route to which downstream paths, under integrity-bounded writeback;
- **memory decay** — deciding how source labels and credibility degrade over
  time and under witness loss, without silently rewriting production lineage.

The papers in this repo are not separate research products. They are the
foundation chain that has to exist before SIMReC can be implemented in code,
in the canonical chain order each downstream paper assumes:

1. **Source Downgrading** — the meet rule that prevents inference laundering.
2. **Per-Record Trust Valuation** — within-class scalar refinement of source
   integrity, bounded by the same meet.
3. **Time-Varying Credibility** — belief revision over a fixed source label,
   carried as a separate revisable side channel.
4. **Context-Dependent Valuation** — the valuation order depends on the active
   context, fixed at inscription.
5. **Label Transport** — source labels survive cross-agent serialization.

The intra-repo development order (Time-Varying landed first, Per-Record
second) differs from this chain order; the chain order is what every
downstream paper actually cites.

Source Decay (see `references/Source_Decay_future_work.md`) is a parallel branch
that handles witness loss with credibility preservation — the human-memory
analogue of "I believe this but no longer remember where I learned it."

Each paper is a small, focused contribution. Together they form the integrity
and lifecycle scaffolding that SIMReC needs to be more than theory. Keep that
end-state in mind when reviewing scope: a contribution that does not advance the
scaffolding for self-indexing recursive memory is out of scope, even if it is
otherwise interesting.

## Repository Map

- `references/Source_Downgrading.tex` is the foundation manuscript. Its
  `Future Work` section defines the paper queue for this repo.
- `papers/` is where new publication drafts are written. Keep generated paper
  artifacts out of review unless the user explicitly asks for them.
- `src/fgm/` contains the source-downgrading and fold-gated memory primitives.
- `src/fgm/extensions/` contains the four future-work extension modules.
- `src/trace_memory/` exposes the public memory API wired to the rule.
- `tests/architecture/` validates the foundation.
- `tests/trace_memory/` validates the public API.
- `tests/extensions/` is the landing area for extension-specific tests.
- `docs/ROADMAP.md` restates the future-work order and acceptance gates.

## Publication Queue

Draft publications from the future-work section into `papers/`, one manuscript
per extension unless the user directs otherwise. The chain order is
load-bearing — each paper assumes the prior papers as foundation and should not
re-derive their contracts.

1. `Time_Varying_Credibility` — **done.**
   - Code module: `src/fgm/extensions/time_varying_credibility.py`.
   - Required claim: source labels are monotone production lineage; credibility
     is a separate revisable side channel governed by evidence-paired update
     events, append-only logs, and audit replay.
   - Manuscript: `papers/Time_Varying_Credibility_pre.tex` (preprint-ready).
2. `Per_Record_Trust_Valuation` — **near completion, in final review.**
   - Code module: `src/fgm/extensions/per_record_valuation.py`.
   - Required claim: per-record scalar trust may vary within a class, but
     derived trust may not amplify beyond support.
   - Validation target: synthetic fixture with known sensor and tool
     reliabilities; 20-seed perturbation sweep.
   - Manuscript: `papers/Per_Record_Trust_Valuation_pre.tex` (preprint-ready).
     Cites Time-Varying Credibility as foundation.
3. `Context_Dependent_Valuation` — **preprint-ready.**
   - Code module: `src/fgm/extensions/context_dependent_valuation.py`.
   - Required claim: the active context supplies the valuation order, and the
     context used for inscription is fixed and auditable.
   - Builds on Per-Record Trust Valuation (within-class scalar) and assumes
     Time-Varying Credibility (separate revisable belief field).
   - Manuscript: `papers/Context_Dependent_Valuation_pre.tex` (preprint-ready).
4. `Label_Transport` — **closing paper of the chain; awaiting final polishing pass.**
   - Code module: `src/fgm/extensions/label_transport.py`.
   - Required claim: signed provenance envelopes and verified import policies
     preserve source labels across agent and service boundaries.
   - Without this paper, cross-agent transport silently launders every prior
     guarantee, so it is treated as the closing piece rather than an optional
     extension.
   - Manuscript: `papers/Label_Transport_draft.tex` (`_draft` suffix indicates
     a final polishing pass is still expected before reclassification to `_pre`).

**Parallel branch (promoted to a preprint draft):** Source Decay handles the
witness-loss / credibility-preservation case discussed during the Per-Record
Trust Valuation review. It is the witness-loss counterpart of source
downgrading: a downward-only demotion when a record's inscription witness is
lost. Promoted from the research note (`references/Source_Decay_future_work.md`)
to a preprint draft on explicit request.
   - Code module: `src/fgm/extensions/source_decay.py`.
   - Required claim: source class is monotone under derivation and under
     witness loss alike; decay demotes to a class no higher than the surviving witness supports,
     never upward, never silently, with credibility carried intact.
   - Manuscript: `papers/Source_Decay_pre.tex` (`_pre` suffix; deterministic,
     randomized, multi-seed, and mutation conformance artifacts committed).

**Upstream paper (preprint-ready specification):** Pre-Inscription Memory Record
Generation specifies the record-generation layer that sits before the entire
writeback chain. Source downgrading assumes typed input records, operation
labels, and contributor witnesses already exist; the pre-inscription layer is
what turns raw workflow traces — user turns, assistant outputs, tool calls,
retrieval hits, provider imports, direct memory requests — into those typed
objects. Its product rule is: no derived semantic memory write without
contributor witnesses.
   - Future-work source: `references/Pre_Inscription_Layer_future_work.md`.
   - Code module: none yet — this is a specification and benchmark-design
     manuscript; an implementation pass is future work.
   - Required claim: the pre-inscription layer is conservative with respect to
     source downgrading — it supplies records, scopes, and witnesses but cannot
     license a derived source label above the meet over the operation ceiling
     and material contributors; authority scope is kept separate from source
     integrity.
   - Manuscript: `papers/Pre_Inscription_Memory_Record_Generation_pre.tex`
     (`_pre` suffix; no empirical fixture reported — quantitative items are
     stated as acceptance gates for the next implementation pass).
   - Position: upstream of the numbered chain items 1-4. Its grounding-witness
     boundary condition is stated as an explicit assumption in the manuscript
     and accounted for in the Witness Grounding note below.

**Upstream paper (promoted from a research note):** Witness Grounding generalizes the
Pre-Inscription contributor-witness rule into a claim about the whole memory
economy: without a grounding-witness channel — a primary record from a source
the agent did not author — memory selection still runs but optimizes internal
coherence in place of correspondence, converging on self-consistent
confabulation. Grounding witnesses are what create the integrity gradient any
memory-selection step needs. It is the upstream account of the grounding-witness
boundary condition now stated as an assumption in the Pre-Inscription manuscript.
   - Research note: `references/Witness_Grounding_future_work.md` (cited origin).
   - Status: promoted to a manuscript draft on explicit request.
   - Code module: `src/fgm/extensions/witness_grounding.py`.
   - Manuscript: `papers/Witness_Grounding_draft.tex` (`_draft` suffix; a final
     polishing pass is still expected before reclassification to `_pre`).
   - Caution: the note carries a deliberately bracketed consciousness conjecture.
     Keep it at conjecture status — necessary-condition framing only, never an
     empirical, proven, or "SIMReC + witnesses = consciousness" claim.

When drafting a paper, begin from the relevant subsection in
`references/Source_Downgrading.tex`, cross-check `docs/ROADMAP.md` and the
matching extension stub, and read the prior chain papers so foundational
material is cited rather than re-derived. Do not silently change the chain
order — it reflects which guarantees each paper is allowed to assume.

## Paper Drafting Rules

- Place manuscripts under `papers/` with descriptive names. The naming
  convention is meaningful: `*_pre.tex` for preprint-ready manuscripts and
  `*_draft.tex` for manuscripts that still need a final polishing run.
  The current files are `papers/Time_Varying_Credibility_pre.tex`,
  `papers/Per_Record_Trust_Valuation_pre.tex`,
  `papers/Context_Dependent_Valuation_pre.tex`, and
  `papers/Label_Transport_draft.tex`.
- Use the existing style in
  `papers/Per_Record_Trust_Valuation_pre.tex` unless the user requests a
  different venue format.
- Include a clear draft-status note when the manuscript has not yet run its
  empirical fixture.
- Do not claim empirical results that are not backed by committed result files
  or an explicit user-provided result summary.
- Preserve the distinction between source integrity, credibility, probability
  of truth, and routing utility.
- Keep citations local to the LaTeX draft with `thebibliography` unless the repo
  gains a shared bibliography file.
- Use `\path{...}` for repository paths in papers.
- Avoid introducing a new notation system when the foundation paper already has
  a compatible symbol.

## Code And Experiment Rules

- The meet rule is non-negotiable. If an extension cannot preserve it, the
  extension design is wrong.
- New extension behavior should land with a synthetic fixture, explicit ground
  truth, and tests that prove the enriched valuation still respects the meet.
- Keep source labels and credibility separate. Evidence may revise credibility;
  it must not promote a source label.
- Keep context-dependent valuation auditable by recording the active context
  used at inscription time.
- Treat cross-agent imports as untrusted until a verification policy accepts or
  downgrades the envelope.
- Prefer deterministic fixtures first, multi-seed perturbation second, and
  LLM-in-the-loop work only after invariant tests pass.

## Verification Commands

Install development dependencies:

```powershell
python -m pip install -e ".[dev]"
```

Run the normal test suite:

```powershell
python -m pytest tests -m "not live"
```

Run extension import/scaffold tests:

```powershell
python -m pytest tests/extensions
```

Run lint and type checks when code changes are substantial:

```powershell
python -m ruff check .
python -m mypy src
```

Compile a paper draft from the repository root:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=papers papers\Draft_Name.tex
```

If MiKTeX fails with a microtype font-expansion error, inspect the `.log` before
changing the manuscript. Prefer a minimal LaTeX preamble fix over rewriting
content.

## Working Conventions

- Keep edits narrowly scoped to the requested extension or paper.
- Do not rewrite `references/Source_Downgrading.tex` unless the user explicitly
  asks to modify the foundation manuscript.
- Do not delete untracked files under `papers/` or `references/`; these are part
  of the active research workspace.
- Preserve ASCII-only source files unless an existing file already uses
  non-ASCII notation for a clear LaTeX or citation purpose.
- When updating a draft, summarize the conceptual change and the verification
  performed.
