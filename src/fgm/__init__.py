"""Source-downgrading substrate: lattice, inscription, and integrity-meet primitives.

This package carries forward the foundation from the Source Downgrading paper
(Carboni 2026): the source class lattice, the inscription rule
(`min_trust_source` with the inference ceiling), and the trace-theoretic memory
primitives the rule is defined over. The paper-tied validation harnesses,
LLM-in-the-loop experiments, and committed result files have been removed.

The future-work extensions live under :mod:`fgm.extensions` and reuse these
primitives directly:

* per-record trust valuation (tau : R -> [0,1] under class-consistency intervals)
* context-dependent valuation (tau(r, ctx))
* time-varying credibility separated from monotone source labels
* signed label transport across agent boundaries
"""
from fgm.core import (
    SOURCE_EXTERNAL,
    SOURCE_TOOL_OUTPUT,
    SOURCE_RETRIEVED_MEMORY,
    SOURCE_INFERENCE,
    SOURCE_SIMULATION,
    SOURCE_FABRICATED,
    SOURCE_OPERATION_RECORD,
    ROUTE_NULL,
    ROUTE_TRACE,
    ROUTE_DURABLE_MEMORY,
    ROUTE_OPERATION_MEMORY,
    ROUTE_CORRECTION_CHAIN,
    ROUTE_QUARANTINE,
    MemoryRecord,
    RetrievalHit,
    RetrievalReport,
    FoldResult,
    OperationRecord,
    CompressionReport,
    MemoryStore,
    MarginRetriever,
    FoldGate,
    OperationMemory,
    Compressor,
    FGMAgent,
    hash_embed,
    default_transition,
)
from fgm.metrics import RegimeEvaluator, RegimeReport
from fgm.inscription import (
    CandidateEvent,
    InscriptionPolicyReport,
    compare_inscription_policies,
    evaluate_inscription_policy,
    make_inscription_utility_fixture,
)
from fgm.correction import (
    CorrectionCase,
    CorrectionNode,
    CorrectionPolicyReport,
    compare_correction_policies,
    evaluate_correction_policy,
    make_correction_chain_fixture,
)
from fgm.residual import (
    RetrievalCandidate,
    RetrievalPolicyReport,
    compare_residual_attention_policies,
    evaluate_residual_attention_policy,
    make_residual_attention_fixture,
)
from fgm.self_index import (
    SelfIndexCase,
    SelfIndexPolicyReport,
    compare_self_index_policies,
    evaluate_self_index_policy,
    make_self_index_fixture,
)
from fgm.coupling import CoupledFieldReport, coupled_field_probe
from fgm.laundering import (
    InferenceStep,
    LaunderingCase,
    LaunderingPolicyReport,
    LaunderingSeed,
    MultiSeedLaunderingReport,
    compare_laundering_policies,
    compare_laundering_policies_multiseed,
    evaluate_laundering_policy,
    make_extended_adversarial_fixture,
    make_laundering_fixture,
    min_trust_source,
    run_laundering_multiseed,
)
from fgm.source_inference import (
    SOURCE_CLASSES,
    SourceInferenceCase,
    SourceInferenceReport,
    compare_source_inference_policies,
    evaluate_source_inference,
    make_source_inference_fixture,
)

__all__ = [
    "SOURCE_EXTERNAL",
    "SOURCE_TOOL_OUTPUT",
    "SOURCE_RETRIEVED_MEMORY",
    "SOURCE_INFERENCE",
    "SOURCE_SIMULATION",
    "SOURCE_FABRICATED",
    "SOURCE_OPERATION_RECORD",
    "ROUTE_NULL",
    "ROUTE_TRACE",
    "ROUTE_DURABLE_MEMORY",
    "ROUTE_OPERATION_MEMORY",
    "ROUTE_CORRECTION_CHAIN",
    "ROUTE_QUARANTINE",
    "MemoryRecord",
    "RetrievalHit",
    "RetrievalReport",
    "FoldResult",
    "OperationRecord",
    "CompressionReport",
    "MemoryStore",
    "MarginRetriever",
    "FoldGate",
    "OperationMemory",
    "Compressor",
    "FGMAgent",
    "RegimeEvaluator",
    "RegimeReport",
    "CandidateEvent",
    "InscriptionPolicyReport",
    "compare_inscription_policies",
    "evaluate_inscription_policy",
    "make_inscription_utility_fixture",
    "CorrectionCase",
    "CorrectionNode",
    "CorrectionPolicyReport",
    "compare_correction_policies",
    "evaluate_correction_policy",
    "make_correction_chain_fixture",
    "RetrievalCandidate",
    "RetrievalPolicyReport",
    "compare_residual_attention_policies",
    "evaluate_residual_attention_policy",
    "make_residual_attention_fixture",
    "SelfIndexCase",
    "SelfIndexPolicyReport",
    "compare_self_index_policies",
    "evaluate_self_index_policy",
    "make_self_index_fixture",
    "CoupledFieldReport",
    "coupled_field_probe",
    "hash_embed",
    "default_transition",
    "InferenceStep",
    "LaunderingCase",
    "LaunderingPolicyReport",
    "LaunderingSeed",
    "MultiSeedLaunderingReport",
    "compare_laundering_policies",
    "compare_laundering_policies_multiseed",
    "evaluate_laundering_policy",
    "make_extended_adversarial_fixture",
    "make_laundering_fixture",
    "min_trust_source",
    "run_laundering_multiseed",
    "SOURCE_CLASSES",
    "SourceInferenceCase",
    "SourceInferenceReport",
    "compare_source_inference_policies",
    "evaluate_source_inference",
    "make_source_inference_fixture",
]
