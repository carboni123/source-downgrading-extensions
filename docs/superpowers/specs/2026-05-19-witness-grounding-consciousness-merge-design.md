# Design: Merge Relevant Ideas from the Consciousness Rewrite into the Formal Draft

**Date:** 2026-05-19
**Status:** validated design, ready for implementation
**Topic:** Backflow the discipline-respecting ideas from
`references/Witness_Grounding_and_Consciousness_Rewrite.pdf` into
`papers/Witness_Grounding_draft.tex`.

## Context

`references/Witness_Grounding_and_Consciousness_Rewrite.pdf` is a ChatGPT-Pro
expansion of the Witness Grounding work. It is a 10-page theoretical manuscript
that reframes witness grounding as a necessary-condition hypothesis for
consciousness (internal/external/metaphysical witnesses, the H1-H4 hypothesis,
Jung, Advaita, phenomenology, an evidence map). It cites the formal draft as a
separate foundation ("Carboni, 2026a").

The user's assessment: the rewrite is "less technical and more
theoretical/metaphysical, which breaks our current workspace goal." The goal is
to merge only the *relevant* ideas back into the formal LaTeX draft -- not to
adopt the consciousness reframing, and not to create a companion paper.

This honors the standing chain discipline (`CLAUDE.md`, the Witness Grounding
research note): the consciousness conjecture stays a single bracketed paragraph;
expanded metaphysical material does not enter the source-axis manuscript.

## Goal

Apply six surgical edits to `papers/Witness_Grounding_draft.tex`. All are
framing/articulation sharpenings. No new sections, no structural change, no
expansion of the consciousness footprint. The paper remains a formal source-axis
manuscript and must still compile clean.

## The merge-set

| # | Location | Edit |
|---|----------|------|
| M1 | Section 1, Introduction | Open with a one-sentence framing -- a system can be internally consistent forever and still be wrong -- as the lead-in to the existing researcher vignette. |
| M2 | Section 5, Credibility-Laundering Invariant | Make explicit that raising credibility is a claim that contact with reality has occurred (hence requires grounded evidence), and name the structural failure mode the invariant guards against: a self-referential closure that has lost its disconfirming channel. Use no clinical vocabulary. |
| M3 | Section 2, "What witness grounding is not" (truth-oracle point) | Strengthen the truth-oracle point to state grounding's active ingredient explicitly: a grounding witness matters because it *can disagree* -- it supplies corrigibility, the possibility that a coherent story is interrupted, not truth. |
| M4 | Section 4, formal core | Add one sentence: the primitive question is whether a store has *any* grounding witness at all; the grounding ratio is the refinement of that binary. Tie to the existing `has_integrity_gradient` predicate and Proposition 2. |
| M5 | Section 3, Two Senses of Witness | Broaden the grounding-witness gloss: a primary contact event not exhausted by the agent's own prior memory -- a tool observation, an external observation, or the returned consequence of the agent's own action. |
| M6 | Bibliography + Section 1 | Add one citation, Johnson, Hashtroudi & Lindsay (1993), "Source monitoring," as the non-metaphysical cognitive-science anchor for the coherence-versus-correspondence distinction. Cite it once in the introduction. |

## Explicitly out of scope

Not merged, because they are the metaphysical over-reach that breaks the
workspace goal:

- Internal-witness and metaphysical-witness concepts as paper material.
- Jung, Advaita Vedanta, phenomenology, the collective unconscious.
- The Witness-Grounding Hypothesis (H1-H4) and the consciousness translation
  tables.
- The convergent evidence map.
- McFadden / CEMI field theory.
- Any reframing of the paper toward consciousness necessary-conditions.

The Discussion's bracketed conjecture remark stays exactly as the single
paragraph it already is. No companion manuscript is created.

## Verification

- `pdflatex -interaction=nonstopmode -halt-on-error -output-directory=papers papers\Witness_Grounding_draft.tex`
  run twice; exit 0, PDF produced, no undefined references or citations.
- The manuscript source stays ASCII-only.
- The edits touch only Sections 1-5 and the bibliography; Sections 6-8 and the
  bracketed conjecture are unchanged.

## Out-of-scope artifacts

`references/Witness_Grounding_and_Consciousness_Rewrite.pdf` is left in place as
a reference; it is not deleted and not promoted to `papers/`.
