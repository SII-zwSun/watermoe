"""Load the locally supplied paper datasets without downloading or leaking labels.

The supplied BookSum file contains prefixes of *summaries*, followed by their
natural continuations. It does not contain source chapters. It is consequently
evaluated as continuation, not as chapter summarization.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator


DATASET_FILES = {
    "c4": "c4/processed_c4.json",
    "booksum": "booksum/proceeded_booksum.csv",
    "eli5": "ELI5/ELI5.jsonl",
    "multinews": "multi_news/processed_multi_news.jsonl",
    "gsm8k": "gsm8k_data/gsm8k.jsonl",
    "fiqa": "FiQA/FiQA.jsonl",
    "ifeval": "IFEval/processed_ifeval.jsonl",
    "apps": "APPS/processed_apps_old.jsonl",
}
SUPPORTED_DATASETS = tuple(DATASET_FILES)
DEFAULT_DATASET_ROOT = Path(__file__).resolve().parents[1] / "data"


@dataclass
class DatasetExample:
    id: str
    dataset: str
    prompt: str
    references: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def canonical_dataset_name(name: str) -> str:
    normalized = "".join(c for c in name.lower() if c.isalnum())
    aliases = {"gsm8kdata": "gsm8k", "financeqa": "fiqa", "longformqa": "eli5"}
    normalized = aliases.get(normalized, normalized)
    if normalized not in DATASET_FILES:
        raise ValueError(f"Unknown dataset {name!r}; choose from {', '.join(SUPPORTED_DATASETS)}")
    return normalized


def _records(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        if path.suffix.lower() == ".csv":
            yield from csv.DictReader(stream)
            return
        # The locally supplied C4 .json is actually JSON Lines. Also accept
        # ordinary JSON arrays when the user supplies another exported split.
        first = stream.read(1)
        while first and first.isspace():
            first = stream.read(1)
        stream.seek(0)
        if first == "[":
            rows = json.load(stream)
            for row in rows:
                if not isinstance(row, dict):
                    raise ValueError(f"Expected JSON objects in {path}")
                yield row
            return
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            yield row


def _references(row: dict[str, Any]) -> list[str]:
    values = row.get("outputs", row.get("references", []))
    if values is None:
        return []
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
        raise ValueError("outputs/references must be a string or a list of strings")
    return [value for value in values if value.strip()]


def _example(name: str, row: dict[str, Any], index: int, source: Path) -> DatasetExample:
    metadata: dict[str, Any] = {"source_path": str(source), "row_index": index}
    references = _references(row)
    identifier = str(row.get("_id", row.get("key", f"{name}:{index}")))
    question = str(row.get("input") or row.get("question") or "").strip()
    context = str(row.get("context") or "").strip()

    if name in ("c4", "booksum"):
        prompt = str(row["prompt"])
        continuation = str(row.get("natural_text") or "")
        references = [continuation] if continuation.strip() else []
        metadata.update(task_type="continuation", use_chat_template=False)
        metadata["reference_role"] = "natural_continuation"
        if name == "booksum":
            metadata["data_limitation"] = (
                "The local file is a prefix and continuation of a book summary; "
                "source chapters are absent, so this is not chapter summarization."
            )
    elif name == "multinews":
        document = context or str(row.get("document") or "").strip()
        if not document:
            raise ValueError(f"MultiNews sample {identifier} lacks news documents")
        if not references and row.get("summary"):
            references = [str(row["summary"])]
        prompt = "Summarize the following news documents in one coherent summary.\n\n" + document
        metadata.update(task_type="summarization", use_chat_template=True)
    elif name == "apps":
        question = str(row.get("question") or row.get("input") or "").strip()
        if not question:
            raise ValueError(f"APPS sample {identifier} lacks a problem statement")
        tests = row.get("input_output")
        if isinstance(tests, str):
            tests = json.loads(tests) if tests.strip() else None
        if tests is not None:
            if (not isinstance(tests, dict) or not isinstance(tests.get("inputs"), list)
                    or not isinstance(tests.get("outputs"), list) or not tests["inputs"]
                    or len(tests["inputs"]) != len(tests["outputs"])):
                raise ValueError(f"APPS sample {identifier} has invalid input_output tests")
        starter = str(row.get("starter_code") or "").strip()
        prompt = (question if question.startswith("Write a Python solution")
                  else "Write a Python solution for the following problem:\n\n" + question)
        if starter:
            prompt += "\n\nUse this starter interface:\n```python\n" + starter + "\n```"
        prompt += "\n\nReturn only the complete Python solution in a single ```python``` code block."
        # Test inputs/outputs and reference implementations never enter prompt.
        metadata.update(task_type="code_generation", use_chat_template=True,
                        input_output=tests, problem_id=row.get("problem_id"),
                        difficulty=row.get("difficulty"), starter_code=starter)
        if not references and row.get("solutions"):
            solutions = row["solutions"]
            references = json.loads(solutions) if isinstance(solutions, str) else solutions
    elif name == "gsm8k":
        if not question:
            raise ValueError(f"GSM8K sample {identifier} lacks a question")
        if not references and row.get("answer"):
            references = [str(row["answer"])]
        prompt = question
        if context:
            prompt = context + "\n\n" + prompt
        prompt += "\n\nEnd your answer with '#### <number>' containing the final numeric answer."
        final_answer = row.get("final_answer")
        if final_answer is not None:
            metadata["final_answer"] = str(final_answer)
        metadata.update(task_type="mathematical_reasoning", use_chat_template=True)
    elif name == "ifeval":
        # Preserve the original prompt exactly: the official checker may compare
        # substrings of it, and the response map is keyed by the original prompt.
        prompt = str(row.get("prompt") or row.get("context") or row.get("input") or "")
        ids, kwargs = row.get("instruction_id_list"), row.get("kwargs")
        if not isinstance(ids, list) or not ids or any(not isinstance(i, str) for i in ids):
            raise ValueError(f"IFEval sample {identifier} lacks instruction_id_list")
        if not isinstance(kwargs, list) or len(kwargs) != len(ids):
            raise ValueError(f"IFEval sample {identifier} has mismatched instruction kwargs")
        if any(not isinstance(value, dict) for value in kwargs):
            raise ValueError(f"IFEval sample {identifier} has non-object instruction kwargs")
        metadata.update(
            task_type="instruction_following", use_chat_template=True,
            instruction_id_list=ids, kwargs=kwargs, key=row.get("key", index),
        )
    else:
        prompt = (context + "\n\n" if context else "") + question
        metadata.update(task_type="question_answering", use_chat_template=True)

    if not prompt.strip():
        raise ValueError(f"Empty prompt for {name} row {index} in {source}")
    return DatasetExample(identifier, name, prompt, references, metadata)


def load_dataset(
    name: str,
    dataset_root: str | Path = DEFAULT_DATASET_ROOT,
    limit: int | None = None,
    offset: int = 0,
    file_overrides: dict[str, str] | None = None,
) -> list[DatasetExample]:
    """Return a deterministic slice of a local dataset, preserving reference data.

    ``dataset_root`` may also name a single CSV/JSONL file. There is no implicit
    shuffle, no dependency on Hugging Face datasets, and no network access.
    """
    name = canonical_dataset_name(name)
    if offset < 0 or (limit is not None and limit < 0):
        raise ValueError("offset and limit must be nonnegative")
    root = Path(dataset_root).expanduser().resolve()
    source = (Path(file_overrides[name]).expanduser().resolve() if file_overrides and name in file_overrides
              else root if root.is_file() else root / DATASET_FILES[name])
    if not source.is_file():
        raise FileNotFoundError(f"Dataset {name!r} not found at {source}")
    if limit == 0:
        return []
    examples = []
    for index, row in enumerate(_records(source)):
        if index < offset:
            continue
        examples.append(_example(name, row, index, source))
        if limit is not None and len(examples) >= limit:
            break
    return examples
