# Time-Varying Credibility Delta Report

This report records the claim-to-evidence changes made for
`papers/Time_Varying_Credibility_pre.tex`.

## Claims Moved From Planned To Validated

| Claim | Evidence |
| --- | --- |
| The executable harness exists at the paper's named paths. | `src/fgm/extensions/time_varying_credibility.py`, `tests/extensions/test_time_varying_credibility.py`, `tests/extensions/test_time_varying_credibility_properties.py`, `tests/extensions/test_time_varying_credibility_mutation.py`, `benchmarks/time_varying_credibility.py`, `benchmarks/time_varying_credibility_properties.py`, `benchmarks/time_varying_credibility_mutation.py`, `benchmarks/time_varying_credibility_all.py` |
| The deterministic fixture covers six case families. | `results/architecture/time_varying_credibility_summary.json` lists `confirmation_cascade`, `discrediting_cascade`, `self_confirmation_attempt`, `cross_derivation_cycle`, `multi_step_derivation_caps`, and `audit_replay_tamper`. |
| The fixture compares nine policies and every negative control hits its predicted failure mode. | `results/architecture/time_varying_credibility_summary.json` records counts for the proposed rule, seven negative controls, and the attestation-only control, including the `credibility_only_source_path` routing-policy control. |
| The proposed rule has zero accepted source, closure, evidence-witness, source-admissibility, direction, registry, drift, attestation, replay, routing-policy, and routing-contract violations. | `results/architecture/time_varying_credibility_summary.json` reports zero for the proposed rule's accepted-record pass criteria under `credibility_layered`. |
| Route admission is now audited as an explicit source-guarded route object instead of a predicate-only decision. | `src/fgm/extensions/time_varying_credibility.py` defines `RouteSpec` and `audit_routing_policy`; `tests/extensions/test_time_varying_credibility.py` rejects `credibility_only_source_path`; the deterministic summary records `routing_policy_violations = 1` for both invalid routing controls. |
| Credibility events now commit a temporal evidence witness and replay uses the witnessed evidence state. | `src/fgm/extensions/time_varying_credibility.py` defines `EvidenceTemporalWitness`, includes it in event hashes, and audits witness resolution. `tests/extensions/test_time_varying_credibility.py` checks witness commitment and tamper detection. |
| Attestation is now a verification relation over the rule channel, evidence, witness, timestamp, and token. | `RegisteredRule.attestation_verifier`, `verify_attestation`, and the updated attestation token path replace the previous hash-label equality check; `test_attestation_token_must_verify_against_snapshot_witness` covers the negative case. |
| Replay soundness is explicitly conditioned on an anchored log head or registry root. | The manuscript adds Assumption A1 and the harness records `policy_registry_root` in committed events; audit replay rejects registry-root mismatches. |
| Primary and derived inscription now have separate executable entry points. | `inscribe_primary_record` resolves channel source and channel credibility caps; `inscribe_derived_record` requires non-empty contributors and applies the contributor-minimum plus operation cap. |
| The bidirectional closure rule moved from spec-only to harness-validated. | `tests/extensions/test_time_varying_credibility.py` rejects ancestor, descendant, and shared-provenance evidence at Update time and confirms strict audit replay catches descendant/shared events committed by a closure-permissive mutant. `results/architecture/time_varying_credibility_properties_summary.json` records 751 self/ancestor closure attempts (483 self and 268 ancestor-side in-closure cases), 514 descendant attempts, and 510 shared-provenance attempts. |
| Direction consistency and policy-registry membership moved from spec-only to harness-validated. | `tests/extensions/test_time_varying_credibility.py` rejects direction mismatches and unregistered rule ids at Update time, and audit replay catches direction and registry-content mismatches. The property artifact records 505 direction-mismatch attempts and 494 unregistered-rule attempts. |
| The 20-seed perturbation sweep preserves the proposed zero-violation profile. | `results/architecture/time_varying_credibility_multiseed_summary.json` reports `max = 0.0` for the proposed rule's source, closure, evidence-witness, source-admissibility, direction, registry, drift, replay, routing-policy, routing-contract, cap, evidence-anchor, and attestation violation counts. |
| The randomized update-DAG harness runs and supports the stated conformance claim. | `results/architecture/time_varying_credibility_properties_summary.json` reports 500 trials, 6,000 candidate updates, 1,684 admissible events, 4,316 inadmissible events, zero false-positive rejections, zero false-negative admissions, and zero accepted-record audit violations. |
| Seeded mutation testing detects every listed guard-removal mutant. | `results/architecture/time_varying_credibility_mutation_summary.json` reports 11 mutants, 11 detections, and detection rate 1.0. The pytest guard in `tests/extensions/test_time_varying_credibility_mutation.py` requires the full catalog to be detected. |
| The related-work gap is closed for expected belief-revision literature. | `papers/Time_Varying_Credibility_pre.tex` now positions the contribution against AGM belief revision, iterated belief revision, truth-maintenance systems, nonmonotonic/default reasoning, and database provenance/confidence propagation. |
| Generated artifacts are reproducible from repository commands. | `results/architecture/time_varying_credibility_artifact_manifest.json` records commands and SHA-256 checksums for all four generated JSON summaries. |

## Future Work Collapsed Into Main Body

| Item | Reason |
| --- | --- |
| Executable six-case conformance fixture | Implemented and reported in Section 7, with deterministic JSON output. |
| Nine-policy negative-control comparison | Implemented and reported in Section 7, including each control's predicted failure count. |
| Source-guarded routing contract | Implemented as route objects with static routing-policy audit and a credibility-only source-path negative control. |
| Temporal evidence witnesses | Implemented as committed snapshot witnesses and checked during strict audit replay. |
| Attestation verification relation | Implemented as token verification against the registered attestation verifier rather than channel-hash equality alone. |
| Anchored-head and prefix-rewrite probes | Implemented with per-record trusted log heads and registry roots; prefix rewrites that recompute local hashes but leave the trusted head stale are rejected. |
| Split primary/derived inscription API | Implemented with `inscribe_primary_record` and `inscribe_derived_record`, with tests for channel caps and non-empty contributors. |
| 20-seed credibility perturbation sweep | Implemented and reported in Section 7 and the multiseed JSON summary. |
| 500-trial randomized update-DAG harness | Implemented and reported in Section 7 and the properties JSON summary. |
| Audit-replay tamper detection | Implemented as C6; the proposed rule rejects the tampered record during audit replay. |
| Full bidirectional closure probes | Ancestor, descendant, and shared-provenance variants are covered by unit tests, randomized event types, and mutation probes. |
| Direction and policy-registry probes | Implemented at Update time, strict audit replay, randomized event generation, and mutation probes. |
| Mutation-testing pass | Implemented in `benchmarks/time_varying_credibility_mutation.py`; the artifact records 11/11 detections, including route-source-guard, temporal-witness, attestation-verification, and prefix-rewrite probes. |

## Future Work Retained

| Item | Reason retained |
| --- | --- |
| Confidence layer | The current harness validates credibility updates, not the system's confidence in labels, credibility estimates, or update operations. |
| Calibration of `chi_t` | The kernel output is a policy score; no artifact calibrates it as a probability of truth. |
| Adversarial confirmation streams | The randomized harness covers syntactic admissibility and inadmissibility, not content-correlated adversarial evidence that satisfies all syntactic checks. |
| Operational semantics and preservation proofs | The current paper remains a specification-plus-harness contribution; it does not prove preservation over arbitrary transition sequences. |
| Cross-agent transport of the credibility log | The current artifacts are single-repo, single-agent conformance checks and do not implement signed envelope transport. |
| arXiv release packaging | The local checkout has no public `origin` remote, no release commit pinning the current edits, and no archived snapshot DOI. These remain release blockers before arXiv v1 upload. |

## Commands Used For Regeneration

```powershell
python benchmarks/time_varying_credibility_all.py
python -m pytest tests/extensions/test_time_varying_credibility.py tests/extensions/test_time_varying_credibility_properties.py tests/extensions/test_time_varying_credibility_mutation.py
```
