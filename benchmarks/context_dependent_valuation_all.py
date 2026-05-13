"""Regenerate context-dependent valuation artifacts and a checksum manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "architecture"),
        help="Directory for JSON result summaries.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    commands = [
        (
            [sys.executable, str(ROOT / "benchmarks" / "context_dependent_valuation.py")],
            "python benchmarks/context_dependent_valuation.py",
        ),
        (
            [
                sys.executable,
                str(ROOT / "benchmarks" / "context_dependent_valuation_properties.py"),
            ],
            "python benchmarks/context_dependent_valuation_properties.py",
        ),
    ]
    for command, _ in commands:
        subprocess.run([*command, "--output-dir", str(output_dir)], check=True)

    files = [
        output_dir / "context_dependent_valuation_summary.json",
        output_dir / "context_dependent_valuation_multiseed_summary.json",
        output_dir / "context_dependent_valuation_jitter_sweep_summary.json",
        output_dir / "context_dependent_valuation_properties_summary.json",
    ]
    manifest: dict[str, Any] = {
        "commands": [
            f"{display_command} --output-dir {output_dir.relative_to(ROOT)}"
            for _, display_command in commands
        ],
        "files": {
            str(path.relative_to(ROOT)): {
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in files
        },
    }
    _write_json(output_dir / "context_dependent_valuation_artifact_manifest.json", manifest)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
