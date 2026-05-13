"""Regenerate time-varying credibility artifacts and a checksum manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional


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
            [sys.executable, str(ROOT / "benchmarks" / "time_varying_credibility.py")],
            "python benchmarks/time_varying_credibility.py",
        ),
        (
            [
                sys.executable,
                str(ROOT / "benchmarks" / "time_varying_credibility_properties.py"),
            ],
            "python benchmarks/time_varying_credibility_properties.py",
        ),
        (
            [
                sys.executable,
                str(ROOT / "benchmarks" / "time_varying_credibility_mutation.py"),
            ],
            "python benchmarks/time_varying_credibility_mutation.py",
        ),
    ]
    for command, _ in commands:
        subprocess.run([*command, "--output-dir", str(output_dir)], check=True)

    files = [
        output_dir / "time_varying_credibility_summary.json",
        output_dir / "time_varying_credibility_multiseed_summary.json",
        output_dir / "time_varying_credibility_properties_summary.json",
        output_dir / "time_varying_credibility_mutation_summary.json",
    ]
    manifest: dict[str, Any] = {
        "paper_version": "arXiv-v1",
        "git_commit": _git_commit(),
        "dirty_tree": _git_dirty(),
        "python_version": sys.version,
        "dependency_lock_hash": _dependency_lock_hash(),
        "commands": [
            f"{display_command} --output-dir {output_dir.relative_to(ROOT)}"
            for _, display_command in commands
        ],
        "input_seeds": {
            "deterministic_fixture": [0],
            "multiseed": list(range(20)),
            "randomized_update_trials": list(range(500)),
            "mutation_catalog": "seeded deterministic probes",
        },
        "files": {
            str(path.relative_to(ROOT)): {
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in files
        },
    }
    manifest_path = output_dir / "time_varying_credibility_artifact_manifest.json"
    _write_json(manifest_path, manifest)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _git_dirty() -> Optional[bool]:
    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return bool(status.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _dependency_lock_hash() -> dict[str, Optional[str]]:
    candidates = ["uv.lock", "poetry.lock", "pdm.lock", "requirements.txt", "pyproject.toml"]
    for candidate in candidates:
        path = ROOT / candidate
        if path.exists():
            return {"path": candidate, "sha256": _sha256(path)}
    return {"path": None, "sha256": None}


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
