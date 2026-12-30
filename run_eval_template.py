#!/usr/bin/env python3
"""Minimal inference template defining the Vox-Infinity JSONL output contract.

Plug in your spoken language model in `load_model()` and `generate_answer()`.
Leave model/generation hyperparameters in config.yaml to match your setup.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_model(model_path: str, config: dict[str, Any]) -> Any:
    """TODO: Load your model, processor/tokenizer, and positional configuration."""
    raise NotImplementedError("Implement model loading for your target SLM.")


def generate_answer(
    model: Any,
    history_turns: list[dict[str, Any]],
    question: dict[str, Any],
    *,
    history_modality: str,
    question_modality: str,
    config: dict[str, Any],
) -> str:
    """TODO: Run inference on chronological history turns followed by the final question."""
    raise NotImplementedError("Implement turn-by-turn or full-context generation for your target SLM.")


def append_prediction(
    output_path: Path,
    *,
    session_id: str,
    question_id: str,
    question: str,
    options: str,
    correct_answer: str,
    model_output: str,
    history_duration: float,
) -> None:
    """Write one prediction row matching the schema expected by run_judge.py and summarize.py."""
    record = {
        "session_id": str(session_id),
        "question_id": str(question_id),
        "question": question,
        "options": options,
        "correct_answer": correct_answer,
        "model_output": model_output,
        "history_duration": float(history_duration),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Vox-Infinity inference template.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args()
    print(f"Template ready. Fill in load_model(), generate_answer(), and {args.config} to run inference.")


if __name__ == "__main__":
    main()
