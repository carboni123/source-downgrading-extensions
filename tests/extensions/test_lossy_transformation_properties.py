"""Randomized property checks for lossy memory transformation."""
from __future__ import annotations

import pytest

from fgm.extensions.lossy_transformation import (
    run_lossy_transformation_multiseed,
    run_lossy_transformation_properties,
)


@pytest.mark.parametrize("seed", [0, 1, 7])
def test_valid_transformations_accept_and_tampered_reject(seed: int) -> None:
    summary = run_lossy_transformation_properties(trials=300, seed=seed)

    assert summary["pass"]
    assert summary["accepted_valid_transformations"] == 300
    assert summary["tampered_rejections"] == 300


def test_multiseed_jitter_keeps_the_fixture_passing() -> None:
    summary = run_lossy_transformation_multiseed(seeds=range(20), jitter=0.01)

    assert summary["all_pass"]
    assert summary["max"]["false_acceptance_rate"] == 0.0
    assert summary["max"]["outcome_mismatch"] == 0.0
