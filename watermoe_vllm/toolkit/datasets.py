"""Local, task-aware dataset registry with a common JSONL interchange schema.

No datasets or models are downloaded implicitly. Existing paper datasets reuse
the original corrected loaders; additional datasets accept their public export
fields or {id,prompt,references,metadata} records. Answers/tests stay in metadata.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from ..data import DEFAULT_DATASET_ROOT, DATASET_FILES as LEGACY_FILES, DatasetExample, _example, _records


@dataclass(frozen=True)
class SamplingBudget:
    min_tokens: int = 0
    max_tokens: int = 256
    temperature: float = 1.0
    top_p: float = 1.0

    def __post_init__(self) -> None:
        import math
        if isinstance(self.min_tokens, bool) or not isinstance(self.min_tokens, int) or self.min_tokens < 0:
            raise ValueError("min_tokens must be a nonnegative integer")
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int) or self.max_tokens < max(1, self.min_tokens):
            raise ValueError("max_tokens must be positive and >= min_tokens")
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if not math.isfinite(self.top_p) or not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0,1]")


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    task_type: str
    relative_path: str
    quality_metrics: tuple[str, ...]
    budget: SamplingBudget


_TASKS = {
    "c4": "continuation", "booksum": "continuation", "eli5": "question_answering",
    "multinews": "summarization", "gsm8k": "mathematical_reasoning", "fiqa": "question_answering",
    "ifeval": "instruction_following", "apps": "code_generation",
    "aime": "mathematical_reasoning", "humaneval": "code_generation", "mbpp": "code_generation",
    "code": "code_generation", "codecontests": "code_generation", "mmlu": "multiple_choice", "gov_report": "summarization", "writingbench": "writing",
}
DATASET_FILES = {**LEGACY_FILES, "aime": "aime/aime.jsonl", "humaneval": "humaneval/HumanEval.jsonl",
                 "mbpp": "mbpp/mbpp.jsonl", "code": "code/code.jsonl", "gov_report": "gov_report/gov_report.jsonl",
                 "writingbench": "writingbench/writingbench.jsonl", "mmlu": "mmlu/mmlu.jsonl",
                 "codecontests": "codecontests/codecontests.jsonl"}
DATASETS = {
    name: DatasetSpec(name, task, DATASET_FILES[name],
                      ("pass_at_1", "test_case_pass_rate") if task == "code_generation" else ("exact_match",) if task == "mathematical_reasoning"
                      else ("accuracy_strict", "accuracy_relaxed") if name == "mmlu" else ("ifeval",) if name == "ifeval" else ("rouge", "reference_perplexity") if task != "writing"
                      else ("reference_perplexity", "lexical_diagnostics"),
                      SamplingBudget(0, 1024 if task in ("mathematical_reasoning", "code_generation", "writing") else 256))
    for name, task in _TASKS.items()
}
SUPPORTED_DATASETS = tuple(DATASETS)


def canonical_dataset_name(name: str) -> str:
    normalized = "".join(c for c in name.lower() if c.isalnum())
    aliases = {"gsm8kdata": "gsm8k", "financeqa": "fiqa", "longformqa": "eli5", "govreport": "gov_report",
               "humanevalplus": "humaneval", "aime2024": "aime", "aime2025": "aime", "appsdata": "apps", "codecontest": "codecontests", "codecontent": "codecontests"}
    normalized = aliases.get(normalized, normalized)
    if normalized not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}; choose from {', '.join(SUPPORTED_DATASETS)}")
    return normalized


def _reference_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (str, int, float)):
        return [str(value)]
    if not isinstance(value, list) or any(not isinstance(v, str) for v in value):
        raise ValueError("references must be text or a list of text values")
    return value


def _extended_example(name: str, row: dict[str, Any], index: int, source: Path) -> DatasetExample:
    identifier = str(row.get("id", row.get("task_id", row.get("_id", f"{name}:{index}"))))
    metadata = dict(row.get("metadata") or {})
    if not isinstance(row.get("metadata", {}), dict):
        raise ValueError("metadata must be a JSON object")
    metadata.update(source_path=str(source), row_index=index, task_type=DATASETS[name].task_type)
    metadata.setdefault("use_chat_template", name != "humaneval")
    references = _reference_list(row.get("references", row.get("outputs")))
    prompt = str(row.get("prompt") or "")
    if name == "mmlu":
        choices = row.get("choices", metadata.get("choices"))
        if not isinstance(choices, list) or len(choices) != 4 or not all(isinstance(v, str) for v in choices):
            raise ValueError("MMLU requires four text choices")
        answer = row.get("answer", metadata.get("final_answer"))
        if isinstance(answer, int) and not isinstance(answer, bool) and 0 <= answer < 4:
            answer = "ABCD"[answer]
        if answer not in ("A", "B", "C", "D"):
            raise ValueError("MMLU answer must be A-D or a zero-based integer 0-3")
        metadata.update(final_answer=answer, choices=choices)
        if "subject" in row:
            metadata["subject"] = row["subject"]
        prompt = prompt or str(row.get("question") or "")
        if not prompt.strip():
            raise ValueError("MMLU requires a question or prompt")
        prompt += "\n\n" + "\n".join(f"{label}. {choice}" for label, choice in zip("ABCD", choices))
        prompt += "\n\nAnswer with only the letter A, B, C, or D."
    elif name == "codecontests":
        prompt = prompt or str(row.get("description") or row.get("question") or row.get("input") or "")
        if not prompt.strip():
            raise ValueError(f"CodeContests sample {identifier} requires a problem description or prompt")
        for key in ("name", "source", "cf_contest_id", "cf_index", "time_limit", "memory_limit_bytes", "input_file", "output_file", "source_split"):
            if key in row:
                metadata[key] = row[key]
        inputs, outputs, groups = [], [], {}
        for group in ("public_tests", "private_tests", "generated_tests"):
            tests = row.get(group, {})
            if isinstance(tests, list):
                ins = [test["input"] for test in tests]
                outs = [test["output"] for test in tests]
            elif isinstance(tests, dict):
                ins, outs = tests.get("input", []), tests.get("output", [])
            else:
                raise ValueError(f"Invalid CodeContests {group}")
            if not isinstance(ins, list) or not isinstance(outs, list) or len(ins) != len(outs) or not all(isinstance(v, str) for v in ins + outs):
                raise ValueError(f"Invalid CodeContests {group} input/output pairs")
            inputs.extend(ins)
            outputs.extend(outs)
            groups[group] = len(ins)
        if inputs:
            metadata.update(input_output={"inputs": inputs, "outputs": outputs}, test_groups=groups)
        elif "input_output" in row:
            metadata["input_output"] = row["input_output"]
        prompt += "\n\nWrite a Python program that reads stdin and writes stdout."
    elif name == "aime":
        prompt = prompt or str(row.get("problem") or row.get("question") or row.get("input") or "")
        answer = row.get("answer", row.get("solution_answer", metadata.get("final_answer")))
        if answer is None and row.get("outputs"):
            from ..quality import extract_numeric_answer
            answers = _reference_list(row["outputs"])
            answer = extract_numeric_answer(answers[0]) if answers else None
        if answer is not None:
            metadata["final_answer"] = str(answer)
            if not references:
                references = [str(answer)]
        prompt += "\n\nEnd your answer with \\boxed{<integer>} containing the final answer."
    elif name == "gov_report":
        if not prompt:
            document = row.get("report", row.get("document", row.get("article", row.get("context", ""))))
            if isinstance(document, list):
                document = "\n".join(str(v) for v in document)
            prompt = "Summarize the following government report.\n\n" + str(document)
            if not document:
                raise ValueError(f"GovReport sample {identifier} lacks report text")
        if not references:
            references = _reference_list(row.get("summary", row.get("abstract")))
    elif name == "writingbench":
        prompt = prompt or str(row.get("query") or row.get("instruction") or row.get("input") or row.get("context") or "")
        if "rubric" in row:
            metadata["rubric"] = row["rubric"]
        metadata["quality_limitation"] = "WritingBench rubric/judge scoring requires an explicitly configured evaluator"
    elif name in ("humaneval", "mbpp", "code"):
        prompt = prompt or str(row.get("text") or row.get("question") or row.get("input") or "")
        for key in ("test", "entry_point", "test_list", "test_setup_code", "input_output"):
            if key in row:
                metadata[key] = row[key]
        if name == "humaneval":
            metadata["code_prompt"] = prompt
        if not references:
            references = _reference_list(row.get("canonical_solution", row.get("code")))
    if not prompt.strip():
        raise ValueError(f"Empty prompt for {name} row {index} in {source}")
    return DatasetExample(identifier, name, prompt, references, metadata)


def load_dataset(
    name: str, dataset_root: str | Path = DEFAULT_DATASET_ROOT, limit: int | None = None,
    offset: int = 0, file_overrides: Mapping[str, str] | None = None, *,
    path: str | Path | None = None, budget: SamplingBudget | Mapping[str, Any] | None = None,
) -> list[DatasetExample]:
    """Load a deterministic local slice and attach the dataset's sampling budget.

    Canonical custom records work for every registered dataset. Their explicit
    ``prompt`` is preserved, with references and task test metadata kept separate.
    Supply ``budget`` identically for all compared methods in a length experiment.
    """
    name = canonical_dataset_name(name)
    if offset < 0 or (limit is not None and limit < 0):
        raise ValueError("offset and limit must be nonnegative")
    root = Path(dataset_root).expanduser().resolve()
    override = file_overrides.get(name) if file_overrides else None
    source = Path(path or override).expanduser().resolve() if (path or override) else root if root.is_file() else root / DATASET_FILES[name]
    if not source.is_file():
        raise FileNotFoundError(f"Dataset {name!r} not found at {source}; supply path= with a local JSONL export")
    if limit == 0:
        return []
    selected_budget = budget if isinstance(budget, SamplingBudget) else SamplingBudget(**budget) if budget is not None else DATASETS[name].budget
    examples = []
    seen = set()
    for index, row in enumerate(_records(source)):
        if index < offset:
            continue
        # The canonical interchange schema must be explicit, rather than
        # guessing a raw APPS/IFEval export from the presence of a prompt alone.
        canonical = "prompt" in row and ("metadata" in row or "references" in row)
        if canonical:
            metadata = row.get("metadata", {})
            if not isinstance(metadata, dict):
                raise ValueError("metadata must be a JSON object")
            ex = DatasetExample(str(row.get("id", row.get("_id", f"{name}:{index}"))), name,
                                str(row["prompt"]), _reference_list(row.get("references")), dict(metadata))
            if not ex.prompt.strip():
                raise ValueError(f"Empty prompt for {name} row {index}")
            ex.metadata.setdefault("task_type", DATASETS[name].task_type)
            ex.metadata.setdefault("use_chat_template", name not in ("c4", "booksum", "humaneval"))
        elif name in LEGACY_FILES:
            raw = dict(row)
            if "id" in row:
                raw.setdefault("_id", row["id"])
            ex = _example(name, raw, index, source)
        else:
            ex = _extended_example(name, row, index, source)
        if ex.id in seen:
            raise ValueError(f"Duplicate id {ex.id!r} in dataset slice {name}")
        seen.add(ex.id)
        ex.metadata.update(source_path=str(source), row_index=index, sampling_budget=asdict(selected_budget))
        examples.append(ex)
        if limit is not None and len(examples) >= limit:
            break
    return examples


def dataset_registry() -> dict[str, Any]:
    return {name: asdict(spec) for name, spec in DATASETS.items()}
