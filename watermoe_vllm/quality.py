"""Task-aware quality measurements with explicit optional-dependency coverage.

ROUGE uses Google's ``rouge_score``; IFEval delegates strict and loose checking
to Google's official ``instruction_following_eval`` package. Missing evaluators
are reported as unavailable and are never replaced by made-up zero scores.
"""

from __future__ import annotations

import importlib
import math
import re
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from typing import Any, Iterable

from .data import DatasetExample


ROUGE_SOURCE = "https://github.com/google-research/google-research/tree/master/rouge"
IFEVAL_SOURCE = "https://github.com/google-research/google-research/tree/master/instruction_following_eval"
GSM8K_SOURCE = "https://github.com/openai/grade-school-math/blob/master/grade_school_math/dataset.py"
_NUMBER = r"[-+]?\d[\d,]*(?:\.\d+)?"


def strip_thinking(text: str, *, thinking_expected: bool = False) -> str:
    """Extract visible final text, returning empty for unfinished reasoning.

    Qwen's opening ``<think>`` often belongs to the prompt, so generated output
    can contain only a closing tag. Pass ``thinking_expected=True`` for such a
    thinking model: an output without ``</think>`` is unfinished reasoning.
    """
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].strip()
    if "<think>" in text or thinking_expected:
        return ""
    return text.strip()


def extract_gsm8k_answer(text: str) -> str | None:
    """Original GSM8K ####-marker extraction (no reasoning-number fallback)."""
    match = re.search(r"####\s+(-?[0-9.,]+)", text)
    return match.group(1).strip().replace(",", "") if match else None


def _decimal(text: str | None) -> Decimal | None:
    if text is None:
        return None
    try:
        value = Decimal(text.replace(",", "").rstrip("."))
        return value if value.is_finite() else None
    except InvalidOperation:
        return None


def extract_numeric_answer(text: str) -> Decimal | None:
    """Relaxed GSM8K extraction, separately labeled from official exact match."""
    marked = extract_gsm8k_answer(text)
    if marked is not None:
        return _decimal(marked)
    boxed = re.findall(r"\\boxed\{\s*\$?(" + _NUMBER + r")\s*\}", text)
    if boxed:
        return _decimal(boxed[-1])
    # This relaxed metric intentionally accepts the final number in the *final
    # answer*, after reasoning has been stripped. It is not official GSM8K EM.
    numbers = re.findall(_NUMBER, text)
    return _decimal(numbers[-1]) if numbers else None


def perplexity_from_logprobs(logprobs: Iterable[float | None]) -> dict[str, Any]:
    """Token-weighted PPL from teacher-forced log p(observed token), not sampling.

    The caller must score these observed tokens with an independent, clean
    reference model. Generated-token sampling logprobs are a different measure.
    A leading None (unscorable first token) is allowed; missing interior tokens
    make this measurement unavailable rather than biasing its denominator.
    """
    values = list(logprobs)
    if values and values[0] is None:
        values = values[1:]
    if not values or any(value is None or not math.isfinite(value) or value > 0 for value in values):
        return {"perplexity": None, "token_count": 0, "status": "unavailable"}
    nll = -sum(values)
    mean_nll = nll / len(values)
    return {
        "perplexity": math.exp(mean_nll) if mean_nll < 709 else None,
        "negative_log_likelihood": nll,
        "token_count": len(values),
        "status": "ok" if mean_nll < 709 else "overflow",
    }


def evaluate_sample(
    example: DatasetExample, text: str, *, thinking_expected: bool = False,
) -> dict[str, Any]:
    """Compute dependency-free diagnostics and GSM8K answer correctness."""
    final = strip_thinking(text, thinking_expected=thinking_expected)
    missing = (thinking_expected or "<think>" in text or "</think>" in text) and not final
    words = final.split()
    metrics: dict[str, float] = {
        "character_count": float(len(final)),
        "word_count": float(len(words)),
        "empty_answer_rate": float(not final),
        "missing_final_answer_rate": float(missing),
    }
    for n in (1, 2, 3, 4):
        ngrams = Counter(tuple(words[i:i + n]) for i in range(max(0, len(words) - n + 1)))
        total = sum(ngrams.values())
        if total:
            metrics[f"distinct_{n}"] = len(ngrams) / total
            metrics[f"repetition_{n}"] = 1.0 - len(ngrams) / total

    result: dict[str, Any] = {
        "id": example.id, "dataset": example.dataset, "final_text": final,
        "missing_final_answer": bool(missing), "metrics": metrics,
    }
    if example.dataset == "mmlu":
        gold = example.metadata.get("final_answer", example.references[0] if example.references else None)
        if isinstance(gold, int) and not isinstance(gold, bool) and 0 <= gold < 4:
            gold = "ABCD"[gold]
        if gold not in ("A", "B", "C", "D"):
            result["mmlu_status"] = "unavailable: reference must be A-D or integer 0-3"
        else:
            # Explicit final-answer markers take precedence over reasoning options.
            marked = re.findall(r"(?:final\s+answer|answer|答案)\s*(?:is|为|是|[:：=])?\s*[（(]?([A-D])[)）]?(?![\w])", final, re.IGNORECASE)
            boxed = re.findall(r"\\boxed\{([A-D])\}", final)
            letters = re.findall(r"(?<![\w])([A-D])(?![\w])", final)
            explicit = [value.upper() for value in marked] + boxed
            candidates = set(explicit or letters)
            predicted = next(iter(candidates)) if len(candidates) == 1 else None
            metrics["mmlu_accuracy_strict"] = float(final == gold)
            metrics["mmlu_accuracy_relaxed"] = float(predicted == gold)
            result.update(mmlu_status="ok", predicted_answer=predicted, reference_answer=gold)
    if example.dataset == "gsm8k":
        gold = example.metadata.get("final_answer")
        if gold is None:
            for reference in example.references:
                gold = extract_gsm8k_answer(reference)
                if gold is not None:
                    break
        if gold is None:
            result["gsm8k_status"] = "unavailable: reference lacks a final numeric answer"
        else:
            predicted = extract_gsm8k_answer(final)
            gold = str(gold).replace(",", "").strip()
            numeric, gold_numeric = extract_numeric_answer(final), _decimal(gold)
            metrics["gsm8k_exact_match"] = float(predicted is not None and predicted == gold)
            if gold_numeric is not None:
                metrics["gsm8k_numeric_match_relaxed"] = float(numeric is not None and numeric == gold_numeric)
            result.update(gsm8k_status="ok", predicted_answer=predicted, reference_answer=gold)
    return result


def _load_ifeval(module_name: str) -> Any:
    from .dependencies import enable_vendor
    enable_vendor()
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        if module_name != "instruction_following_eval.evaluation_lib":
            raise
        # Before the 2026 refactor these public functions lived in main.
        try:
            module = importlib.import_module("instruction_following_eval.evaluation_main")
        except ImportError:
            raise exc
    for name in ("InputExample", "test_instruction_following_strict", "test_instruction_following_loose"):
        if not hasattr(module, name):
            raise ImportError(f"{module.__name__} lacks official IFEval API {name}")
    return module


def evaluate_quality(
    examples: list[DatasetExample],
    generations: list[str],
    *,
    bertscore_model: str | None = None,
    bertscore_num_layers: int | None = None,
    bertscore_device: str | None = None,
    ifeval_module: str = "instruction_following_eval.evaluation_lib",
    thinking_expected: bool = False,
    apps_require_tests: bool = False,
    apps_timeout_seconds: float = 120,
    apps_memory_mb: int = 2048,
) -> dict[str, Any]:
    """Evaluate aligned examples and generations; score only the final answer.

    Aggregate values use the valid-example denominator in ``metric_counts``.
    IFEval instruction accuracy is weighted by the number of instructions,
    whereas prompt accuracy is weighted by prompts. Optional metrics with no
    coverage are null. BERTScore is opt-in and records its requested model.
    """
    if len(examples) != len(generations):
        raise ValueError("examples and generations must have the same length")
    if any(not isinstance(text, str) for text in generations):
        raise TypeError("generations must contain strings")
    rows = [evaluate_sample(ex, text, thinking_expected=thinking_expected) for ex, text in zip(examples, generations)]
    availability: dict[str, Any] = {}
    reference_indices = [i for i, ex in enumerate(examples) if ex.references]

    rouge_scorer = None
    if reference_indices:
        try:
            module = importlib.import_module("rouge_score.rouge_scorer")
            rouge_scorer = module.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
            availability["rouge"] = {"status": "ok", "source": ROUGE_SOURCE, "multiple_references": "max_per_metric"}
        except ImportError as exc:
            availability["rouge"] = {"status": "unavailable", "reason": str(exc), "install": "pip install rouge-score", "source": ROUGE_SOURCE}
    else:
        availability["rouge"] = {"status": "not_applicable", "reason": "No references"}
    if rouge_scorer is not None:
        for i in reference_indices:
            scores = [rouge_scorer.score(ref, rows[i]["final_text"]) for ref in examples[i].references]
            for metric in ("rouge1", "rouge2", "rougeL"):
                rows[i]["metrics"][metric] = max(score[metric].fmeasure for score in scores)

    if bertscore_model is None:
        availability["bertscore"] = {"status": "disabled", "reason": "Set bertscore_model to an explicit model identifier or local path"}
    elif not reference_indices:
        availability["bertscore"] = {"status": "not_applicable", "reason": "No references"}
    else:
        try:
            module = importlib.import_module("bert_score")
            options: dict[str, Any] = {"model_type": bertscore_model, "rescale_with_baseline": False}
            if bertscore_num_layers is not None:
                options["num_layers"] = bertscore_num_layers
            if bertscore_device is not None:
                options["device"] = bertscore_device
            scorer = module.BERTScorer(**options)
            # Flatten reference pairs to explicitly support multiple answers.
            owners, candidates, references = [], [], []
            for i in reference_indices:
                for reference in examples[i].references:
                    owners.append(i)
                    candidates.append(rows[i]["final_text"])
                    references.append(reference)
            precision, recall, f1 = scorer.score(candidates, references)
            for metric, values in (("bertscore_precision", precision), ("bertscore_recall", recall), ("bertscore_f1", f1)):
                for i, value in zip(owners, values.tolist()):
                    rows[i]["metrics"][metric] = max(rows[i]["metrics"].get(metric, -1.0), float(value))
            availability["bertscore"] = {"status": "ok", "model": bertscore_model, "multiple_references": "max_per_metric"}
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            availability["bertscore"] = {"status": "unavailable", "reason": str(exc), "model": bertscore_model}

    ifeval_indices = [i for i, ex in enumerate(examples) if ex.dataset == "ifeval"]
    instruction_totals = {mode: [0, 0] for mode in ("strict", "loose")}
    if ifeval_indices:
        try:
            evaluator = _load_ifeval(ifeval_module)
        except (ImportError, OSError) as exc:
            availability["ifeval"] = {"status": "unavailable", "reason": str(exc), "source": IFEVAL_SOURCE}
        else:
            errors = []
            evaluated = 0
            for i in ifeval_indices:
                ex, row = examples[i], rows[i]
                metadata = ex.metadata
                try:
                    inp = evaluator.InputExample(
                        key=metadata.get("key", i), prompt=ex.prompt,
                        instruction_id_list=metadata["instruction_id_list"], kwargs=metadata["kwargs"],
                    )
                    outputs = {}
                    for mode in ("strict", "loose"):
                        outputs[mode] = getattr(evaluator, f"test_instruction_following_{mode}")(inp, {ex.prompt: row["final_text"]})
                    for mode, output in outputs.items():
                        followed = [bool(value) for value in output.follow_instruction_list]
                        row["metrics"][f"ifeval_prompt_{mode}"] = float(output.follow_all_instructions)
                        row[f"ifeval_instructions_{mode}"] = followed
                        instruction_totals[mode][0] += sum(followed)
                        instruction_totals[mode][1] += len(followed)
                    evaluated += 1
                except (ImportError, LookupError, ValueError, TypeError, AttributeError, OSError) as exc:
                    # Unknown instruction versions and missing NLTK resources
                    # must be visible, never silently counted as model failure.
                    row["ifeval_error"] = str(exc)
                    errors.append({"id": ex.id, "error": str(exc)})
            availability["ifeval"] = {
                "status": "ok" if evaluated == len(ifeval_indices) else "partial" if evaluated else "unavailable",
                "evaluated_prompts": evaluated, "total_prompts": len(ifeval_indices),
                "source": IFEVAL_SOURCE, "errors": errors,
            }
    else:
        availability["ifeval"] = {"status": "not_applicable"}

    apps_indices = [i for i, ex in enumerate(examples) if ex.dataset == "apps"]
    if apps_indices:
        from .apps import evaluate_apps, evaluator_status
        evaluated = 0
        for i in apps_indices:
            result = evaluate_apps(examples[i], rows[i]["final_text"],
                                   timeout_seconds=apps_timeout_seconds, memory_mb=apps_memory_mb)
            rows[i]["apps_execution"] = result
            if result["status"] == "ok":
                evaluated += 1
                rows[i]["metrics"].update(apps_pass_at_1=result["pass_at_1"],
                                          apps_test_case_pass_rate=result["test_case_pass_rate"])
            elif apps_require_tests:
                raise ValueError(f"APPS accuracy unavailable for {examples[i].id}: {result}")
        availability["apps"] = {**evaluator_status(),
            "status": "ok" if evaluated == len(apps_indices) else "partial" if evaluated else "unavailable",
            "evaluated_problems": evaluated, "total_problems": len(apps_indices),
            "timeout_seconds_per_problem": apps_timeout_seconds, "memory_mb": apps_memory_mb,
            "metric": "one generated solution per problem; pass@1 requires passing all provided tests"}

    values: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        for name, value in row["metrics"].items():
            if math.isfinite(value):
                values[name].append(value)
    aggregate = {name: sum(items) / len(items) for name, items in values.items()}
    metric_counts = {name: len(items) for name, items in values.items()}
    mmlu_rows = [row for row in rows if row["dataset"] == "mmlu"]
    if mmlu_rows:
        count = sum(row.get("mmlu_status") == "ok" for row in mmlu_rows)
        availability["mmlu"] = {"status": "ok" if count == len(mmlu_rows) else "partial" if count else "unavailable",
                                "evaluated_problems": count, "total_problems": len(mmlu_rows)}
        for metric in ("mmlu_accuracy_strict", "mmlu_accuracy_relaxed"):
            aggregate.setdefault(metric, None)
            metric_counts.setdefault(metric, 0)
    if apps_indices:
        for metric in ("apps_pass_at_1", "apps_test_case_pass_rate"):
            aggregate.setdefault(metric, None)
            metric_counts.setdefault(metric, 0)
    if reference_indices:
        for metric in ("rouge1", "rouge2", "rougeL"):
            aggregate.setdefault(metric, None)
            metric_counts.setdefault(metric, 0)
    if ifeval_indices:
        for mode, (correct, total) in instruction_totals.items():
            aggregate.setdefault(f"ifeval_prompt_{mode}", None)
            metric_counts.setdefault(f"ifeval_prompt_{mode}", 0)
            aggregate[f"ifeval_instruction_{mode}"] = correct / total if total else None
            metric_counts[f"ifeval_instruction_{mode}"] = total
    return {
        "num_examples": len(examples), "aggregate": aggregate,
        "metric_counts": metric_counts, "availability": availability,
        "per_example": rows,
        "protocol": {
            "quality_text": "final answer after </think>; unfinished thinking becomes empty",
            "thinking_expected": thinking_expected,
            "gsm8k_exact_match": GSM8K_SOURCE,
            "gsm8k_numeric_match_relaxed": "Decimal comparison of ####, boxed answer, or last numeric value in final text",
            "reference_metrics_note": "Lexical overlap is a proxy; C4/BookSum continuation references do not define a unique correct continuation.",
        },
    }
