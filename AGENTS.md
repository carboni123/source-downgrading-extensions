# Agent Instructions

This repository develops follow-up work to Carboni (2026), *Source Downgrading:
An Inscription-Integrity Invariant for Derived Memory Records*. Treat the
source-downgrading rule as the load-bearing invariant:

```text
derived trust cannot exceed input trust;
the act of derivation imposes inference as the upper bound.
```

Every code change, experiment, and paper draft must preserve that meet rule. The
extensions in this repository may enrich the valuation that the meet operates
on, but they must not promote derived records beyond their weakest support.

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
per extension unless the user directs otherwise.

1. `Per_Record_Trust_Valuation`:
   - Based on Future Work 1.
   - Code module: `src/fgm/extensions/per_record_valuation.py`.
   - Required claim: per-record scalar trust may vary within a class, but
     derived trust may not amplify beyond support.
   - Validation target: synthetic fixture with known sensor and tool
     reliabilities.
2. `Time_Varying_Credibility`:
   - Based on Future Work 3, but second in the roadmap order.
   - Code module: `src/fgm/extensions/time_varying_credibility.py`.
   - Required claim: source labels are monotone provenance integrity; credibility
     is a separate time-varying side channel.
3. `Context_Dependent_Valuation`:
   - Based on Future Work 2, downstream of per-record valuation and credibility.
   - Code module: `src/fgm/extensions/context_dependent_valuation.py`.
   - Required claim: the active context supplies the valuation order, and the
     context used for inscription is fixed and auditable.
4. `Label_Transport`:
   - Based on Future Work 4.
   - Code module: `src/fgm/extensions/label_transport.py`.
   - Required claim: signed provenance envelopes and verified import policies
     preserve source labels across agent and service boundaries.

When drafting a paper, begin from the relevant subsection in
`references/Source_Downgrading.tex`, then cross-check `docs/ROADMAP.md` and the
matching extension stub. Do not silently change the future-work order.

## Paper Drafting Rules

- Place manuscripts under `papers/` with descriptive names. The naming
  convention is meaningful: `*_pre.tex` for preprint-ready manuscripts and
  `*_draft.tex` for manuscripts that still need a final polishing run. The
  current files are `papers/Time_Varying_Credibility_pre.tex`,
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
