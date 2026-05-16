"""Export the personal AI assistant dataset and validation summary."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fgm.datasets.personal_assistant import (  # noqa: E402
    dataset_summary,
    make_personal_assistant_dataset,
    write_annotations_jsonl,
    write_interactions_jsonl,
    write_personas_jsonl,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--personas-output",
        default=str(ROOT / "datasets" / "personal_assistant" / "personas.jsonl"),
        help="Path for the exported personas JSONL dataset.",
    )
    parser.add_argument(
        "--interactions-output",
        default=str(ROOT / "datasets" / "personal_assistant" / "interactions.jsonl"),
        help="Path for raw user/agent interactions.",
    )
    parser.add_argument(
        "--annotations-output",
        default=str(ROOT / "datasets" / "personal_assistant" / "annotations.jsonl"),
        help="Path for separate JSONL validation annotations.",
    )
    parser.add_argument(
        "--summary-output",
        default=str(ROOT / "results" / "architecture" / "personal_assistant_dataset_summary.json"),
        help="Path for the JSON validation summary.",
    )
    args = parser.parse_args()

    dataset = make_personal_assistant_dataset()
    write_personas_jsonl(Path(args.personas_output), dataset)
    write_interactions_jsonl(Path(args.interactions_output), dataset)
    write_annotations_jsonl(Path(args.annotations_output), dataset)
    _write_json(Path(args.summary_output), dataset_summary(dataset))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
