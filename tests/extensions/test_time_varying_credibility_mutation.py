"""Seeded mutation probes for the time-varying credibility harness."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any


def _load_run_mutation_catalog() -> Any:
    root = Path(__file__).resolve().parents[2]
    module_path = root / "benchmarks" / "time_varying_credibility_mutation.py"
    spec = importlib.util.spec_from_file_location("time_varying_credibility_mutation", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[str(spec.name)] = module
    spec.loader.exec_module(module)
    return module.run_mutation_catalog


def test_seeded_mutation_catalog_detects_all_mutants() -> None:
    summary = _load_run_mutation_catalog()()

    assert summary["mutants_total"] > 0
    assert summary["mutants_detected"] == summary["mutants_total"]
    assert summary["detection_rate"] == 1.0
    assert all(mutant["setup_admitted"] for mutant in summary["mutants"])
