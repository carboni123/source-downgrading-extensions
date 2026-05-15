"""Future-work extensions to the source-downgrading inscription rule.

The four chain submodules correspond one-to-one with the subsections of
Section *Future Work* of Carboni (2026):

* :mod:`fgm.extensions.per_record_valuation` -- §Future Work 1
* :mod:`fgm.extensions.time_varying_credibility` -- §Future Work 3
* :mod:`fgm.extensions.context_dependent_valuation` -- §Future Work 2
* :mod:`fgm.extensions.label_transport` -- §Future Work 4

* :mod:`fgm.extensions.source_decay` -- witness-loss demotion; the
  parallel-branch extension (see ``references/Source_Decay_future_work.md``)
  that governs a second downward-only meet at witness-loss time.

Each extension preserves the integrity-meet rule of §5 of the paper and
only enriches -- or, for source decay, downward-demotes -- the valuation
the meet operates on.
"""
