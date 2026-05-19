"""Smoke test: each extension module loads and exposes its declared primitives."""
import importlib

import pytest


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


@pytest.mark.parametrize("module_name", EXTENSION_MODULES)
def test_module_imports(module_name: str) -> None:
    module = importlib.import_module(module_name)
    assert module.__doc__, f"{module_name} must carry a module docstring"


def test_per_record_valuation_meet_requires_contributors() -> None:
    from fgm.extensions.per_record_valuation import (
        ClassInterval,
        PerRecordValuation,
    )

    valuation = PerRecordValuation(class_intervals={"inference": ClassInterval(0.0, 0.5)})
    with pytest.raises(ValueError):
        valuation.meet([])


def test_contextual_meet_is_stub() -> None:
    from fgm.extensions.context_dependent_valuation import ContextualValuation

    valuation = ContextualValuation()
    with pytest.raises(ValueError):
        valuation.meet([], ctx="planner")


def test_label_transport_verify_rejects_unsigned_envelope() -> None:
    from dataclasses import replace

    from fgm.core import SOURCE_SIMULATION
    from fgm.extensions.label_transport import (
        DEFAULT_KEY_REGISTRY,
        add_transport_record,
        create_envelope,
        verify,
    )

    record = add_transport_record(
        "simulation branch",
        record_id="SIM",
        source_label=SOURCE_SIMULATION,
        tau=0.22,
    )
    envelope = create_envelope(
        record,
        issuer="agent_a",
        signing_key=DEFAULT_KEY_REGISTRY["agent_a"],
    )

    assert verify(envelope)
    assert not verify(replace(envelope, signature="bad-signature"))


def test_credibility_revise_is_stub() -> None:
    from fgm.extensions.time_varying_credibility import (
        CredibilityAnnotation,
        CredibilityUpdate,
        revise,
    )

    revised = revise(
        CredibilityAnnotation(credibility=0.5),
        CredibilityUpdate(record_id="r1", delta=0.1, reason="test"),
    )

    assert revised.credibility == pytest.approx(0.6)
