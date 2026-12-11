"""GSM8K split preparation and JSONL I/O."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable


def extract_ground_truth(answer_text: str) -> str:
    """Return GSM8K's numeric answer, which follows the final ``####`` marker."""
    if "####" not in answer_text:
        raise ValueError("GSM8K answer is missing its #### answer marker")
    answer = answer_text.rsplit("####", maxsplit=1)[1].strip().replace(",", "")
    if not answer:
        raise ValueError("GSM8K answer marker is not followed by a number")
    return answer


def _records(dataset: Iterable[dict[str, Any]], split_name: str) -> list[dict[str, Any]]:
    return [
        {
            "qid": f"{split_name}_{index:05d}",
            "split": split_name,
            "question": row["question"],
            "gt_answer": extract_ground_truth(row["answer"]),
        }
        for index, row in enumerate(dataset)
    ]


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load JSON objects from a JSONL file, reporting malformed line numbers."""
    records: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            records.append(record)
    return records


def write_jsonl(records: Iterable[dict[str, Any]], path: str | Path) -> None:
    """Write JSON objects atomically so an interrupted run cannot truncate a file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = file.name
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        os.replace(temporary_path, destination)
    except Exception:
        if temporary_path is not None:
            Path(temporary_path).unlink(missing_ok=True)
        raise


def prepare_gsm8k(
    output_path: str | Path,
    *,
    seed: int = 42,
    validation_fraction: float = 0.1,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    """Download GSM8K, preserve its official test split, and carve validation from train.

    Hugging Face Datasets performs the split so seed=42 matches the existing
    project notebook's ``train_test_split(test_size=0.1, seed=42)`` behavior.
    """
    destination = Path(output_path)
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"{destination} already exists; pass overwrite=True to replace the split"
        )
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")

    try:
        from datasets import load_dataset
    except ImportError as error:
        raise ImportError(
            "Preparing GSM8K requires the 'datasets' package. "
            "Install it with: pip install datasets"
        ) from error

    gsm8k = load_dataset("openai/gsm8k", "main")
    train_and_validation = gsm8k["train"].train_test_split(
        test_size=validation_fraction,
        seed=seed,
    )
    records = (
        _records(train_and_validation["train"], "train")
        + _records(train_and_validation["test"], "val")
        + _records(gsm8k["test"], "test")
    )
    write_jsonl(records, destination)
    return records
