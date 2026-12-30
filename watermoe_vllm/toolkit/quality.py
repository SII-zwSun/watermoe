"""Dataset-routed quality evaluation, with explicit coverage and code isolation.

SmartWater's original quality scripts execute code in the evaluator process and
can alter APPS expected outputs using a reference solution. Here the corrected
official APPS/IFEval and GSM8K/ROUGE adapters are reused, without repairing gold
tests. Code execution requires an explicitly selected evaluator. Missing metrics
remain null; a generated answer that is absent or incomplete is a task failure.
"""
from __future__ import annotations

from dataclasses import replace
import ast
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from typing import Any, Callable, Iterable, Sequence

from ..data import DatasetExample
from ..quality import evaluate_quality as _legacy_quality
from ..quality import extract_numeric_answer, perplexity_from_logprobs, strip_thinking


def uses_reference_perplexity(dataset: str) -> bool:
    """The dataset registry decides whether PPL is a relevant quality metric."""
    from .datasets import DATASETS, canonical_dataset_name
    return "reference_perplexity" in DATASETS[canonical_dataset_name(dataset)].quality_metrics


def _code_text(text: str) -> str:
    blocks = re.findall(r"```(?:python3?|py)?\s*\n(.*?)```", text, re.DOTALL)
    return blocks[0] if blocks else text


def _program(example: DatasetExample, text: str) -> str | None:
    metadata = example.metadata
    code = _code_text(text)
    if example.dataset == "humaneval":
        test, entry = metadata.get("test"), metadata.get("entry_point")
        if not isinstance(test, str) or not isinstance(entry, str) or not entry.isidentifier():
            return None
        if not re.search(r"(?m)^\s*(?:async\s+)?def\s+" + re.escape(entry) + r"\s*\(", code):
            code = str(metadata.get("code_prompt", example.prompt)) + code
        return code + "\n" + test + "\ncheck(" + entry + ")\n"
    tests = metadata.get("test_list")
    if isinstance(tests, list) and tests and all(isinstance(v, str) for v in tests):
        return str(metadata.get("test_setup_code", "")) + "\n" + code + "\n" + "\n".join(tests)
    test, entry = metadata.get("test"), metadata.get("entry_point")
    if isinstance(test, str) and test.strip():
        program = str(metadata.get("test_setup_code", "")) + "\n" + code + "\n" + test
        if isinstance(entry, str) and entry.isidentifier() and re.search(r"def\s+check\s*\(", test):
            program += "\ncheck(" + entry + ")\n"
        return program
    return None


def resolve_code_evaluator(evaluator, *, timeout_seconds=120, memory_mb=2048):
    """Resolve an explicit JSON backend without enabling execution by default."""
    if evaluator is None or callable(evaluator):
        return evaluator
    if evaluator != "apps_subprocess":
        raise ValueError("code_evaluator must be a callable or 'apps_subprocess'")

    def run(example, text):
        if example.dataset not in ("apps", "codecontests"):
            raise ValueError("apps_subprocess requires APPS-style input/output tests")
        from ..apps import evaluate_apps
        result = evaluate_apps(example, text, timeout_seconds=timeout_seconds, memory_mb=memory_mb)
        return dict(result, isolation="separate Python -I process with time/memory limits; no OS namespace sandbox")

    return run


def preflight_code_quality(options):
    """Check the selected evaluator on known correct/incorrect code before GPU work."""
    if not options.get("allow_code_execution"):
        raise ValueError("APPS benchmark requires quality.allow_code_execution=true")
    example = DatasetExample("preflight", "apps", "Add two integers", [],
        {"input_output": {"inputs": ["1 2\n", "5 7\n"], "outputs": ["3\n", "12\n"]}})
    call_example = DatasetExample("preflight-call", "apps", "Add two integers", [],
        {"input_output": {"inputs": [[1, 2], [5, 7]], "outputs": [3, 12], "fn_name": "add"}})
    names = ["correct", "incorrect", "main_guard", "binary_stdout", "module_dataclass", "call_future_annotations"]
    report = evaluate_quality([example] * 5 + [call_example],
        ["```python\nprint(sum(map(int, input().split())))\n```", "```python\nprint(0)\n```",
         "```python\nimport sys\ndef main():\n    print(sum(map(int, sys.stdin.buffer.read().split())))\nif __name__ == '__main__':\n    main()\n```",
         "import sys\nsys.stdout.buffer.write((str(sum(map(int, input().split())))+'\\n').encode())",
         "from __future__ import annotations\nimport __main__\nfrom dataclasses import dataclass, asdict\nfrom typing import ClassVar\n@dataclass\nclass Answer:\n    value: int\n    tag: ClassVar[str] = 'answer'\nassert __main__.Answer is Answer\nprint(sum(asdict(Answer(sum(map(int, input().split())))).values()))",
         "from __future__ import annotations\nclass Solution:\n    def add(self, a: int, b: int) -> int:\n        return a+b"],
        **{key: value for key, value in options.items() if key not in
           ("enabled", "reference_logprobs", "reference_deployment", "reference_prompt_format", "thinking_expected")})
    values = [row["metrics"].get("code_pass_at_1") for row in report["per_example"]]
    if values != [1., 0., 1., 1., 1., 1.]:
        failures = [dict(case=name, execution=row.get("code_execution")) for name, row, value, expected in
            zip(names, report["per_example"], values, [1., 0., 1., 1., 1., 1.]) if value != expected]
        raise RuntimeError(f"APPS evaluator preflight failed: {failures}")
    return {"status": "ok", "correct_solution_pass_at_1": values[0],
        "incorrect_solution_pass_at_1": values[1], "main_guard_solution_pass_at_1": values[2],
        "cases": dict(zip(names, values)),
        "evaluators": [row["code_execution"].get("evaluator") for row in report["per_example"]],
        "evaluator": options.get("code_evaluator", "sandbox_command")}


class SandboxCodeEvaluator:
    """Run tests through a caller-configured OS/container sandbox, never a shell.

    ``command`` must contain ``{program}``, and may contain ``{python}`` and
    ``{directory}``. The operator configures mounts, disabled network, process
    limits and filesystem isolation. This adapter enforces wall time and kills
    the wrapper process group; it does not claim to create an OS sandbox itself.
    APPS uses the repository's pinned official evaluator inside the same wrapper.
    """
    def __init__(self, command: Sequence[str], *, timeout_seconds: float = 120, memory_mb: int = 2048):
        if isinstance(command, str) or not command or not any("{program}" in token for token in command):
            raise ValueError("sandbox_command must be an argument list containing {program}")
        from ..apps import validate_code_limits
        validate_code_limits(timeout_seconds, memory_mb)
        self.command = tuple(command)
        self.timeout_seconds = timeout_seconds
        self.memory_mb = memory_mb

    def __call__(self, example: DatasetExample, text: str) -> dict[str, Any]:
        is_apps = example.dataset in ("apps", "codecontests")
        program = None if is_apps else _program(example, text)
        if is_apps:
            from ..apps import VENDOR, evaluator_status, apps_tests_error
            status = evaluator_status()
            if status["status"] != "ok":
                return status
            tests = example.metadata.get("input_output")
            error = apps_tests_error(tests)
            if error:
                return {"status": "unavailable", "reason": error}
        elif program is None:
            return {"status": "unavailable", "reason": "Executable reference tests are missing"}
        with tempfile.TemporaryDirectory(prefix="watermoe-toolkit-code-") as temp:
            directory = Path(temp)
            script, result = directory / "program.py", directory / "result.json"
            if is_apps:
                from ..apps import VENDOR, extract_code
                shutil.copyfile(VENDOR / "testing_util.py", directory / "testing_util.py")
                request = {"code": extract_code(text), "tests": tests,
                           "memory_mb": self.memory_mb, "timeout_seconds": self.timeout_seconds}
                (directory / "request.json").write_text(json.dumps(request), encoding="utf-8")
                worker = Path(__file__).resolve().parents[1] / "apps_worker.py"
                script.write_text("import sys\nsys.argv = ['worker', 'request.json', 'result.json', '.']\n" + worker.read_text(), encoding="utf-8")
            else:
                # Catch SystemExit as a solution failure and require an explicit
                # test completion result; exit(0) alone never passes a problem.
                script.write_text(
                    "import json, math, resource\nfrom pathlib import Path\n"
                    f"resource.setrlimit(resource.RLIMIT_AS, ({self.memory_mb * 1024**2}, {self.memory_mb * 1024**2}))\n"
                    "resource.setrlimit(resource.RLIMIT_FSIZE, (8388608, 8388608))\n"
                    "resource.setrlimit(resource.RLIMIT_CORE, (0, 0))\n"
                    f"resource.setrlimit(resource.RLIMIT_CPU, ({max(1, math.ceil(self.timeout_seconds))}, {max(1, math.ceil(self.timeout_seconds))}))\n"
                    "try:\n"
                    f"    exec(compile({program!r}, '<generated_solution_and_tests>', 'exec'), {{}})\n"
                    "except BaseException as exc:\n"
                    "    report = {'status': 'ok', 'pass_at_1': 0.0, 'failure': type(exc).__name__}\n"
                    "else:\n"
                    "    report = {'status': 'ok', 'pass_at_1': 1.0}\n"
                    "Path('result.json').write_text(json.dumps(report))\n", encoding="utf-8")
            command = [token.replace("{program}", str(script)).replace("{directory}", temp).replace("{python}", sys.executable) for token in self.command]
            environment = {key: value for key, value in os.environ.items() if key in ("PATH", "LD_LIBRARY_PATH", "LANG", "LC_ALL")}
            environment.update(HOME=temp, TMPDIR=temp, CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
            try:
                with (directory / "worker.log").open("w") as log:
                    child = subprocess.Popen(command, cwd=temp, env=environment, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    try:
                        child.wait(timeout=self.timeout_seconds)
                    except subprocess.TimeoutExpired:
                        from ..apps import collect_apps_result, stop_code_worker
                        stop_code_worker(child)
                        if is_apps:
                            return collect_apps_result(directory, child.returncode, status, len(tests["inputs"]), timed_out=True)
                        return {"status": "ok", "pass_at_1": 0.0, "failure": "timeout"}
                if is_apps:
                    from ..apps import collect_apps_result
                    report = collect_apps_result(directory, child.returncode, status, len(tests["inputs"]))
                    report["isolation"] = "caller_configured_command; OS isolation must be provided and verified by the operator"
                    return report
                if not result.is_file():
                    return {"status": "unavailable", "reason": "Sandbox/worker terminated without a test result", "returncode": child.returncode}
                report = json.loads(result.read_text(encoding="utf-8"))
                report["isolation"] = "caller_configured_command; OS isolation must be provided and verified by the operator"
                return report
            except (OSError, ValueError) as exc:
                return {"status": "unavailable", "reason": str(exc)}


def evaluate_quality(
    examples: list[DatasetExample], generations: list[str], *,
    thinking_expected: bool | Sequence[bool] = False,
    allow_code_execution: bool = False,
    code_evaluator: Callable[[DatasetExample, str], dict[str, Any]] | str | None = None,
    sandbox_command: Sequence[str] | None = None,
    reference_logprobs: Sequence[Iterable[float | None] | None] | None = None,
    code_timeout_seconds: float = 120, code_memory_mb: int = 2048,
    **kwargs: Any,
) -> dict[str, Any]:
    """Route quality by dataset while retaining raw per-example coverage.

    PPL requires teacher-forced observed-token log probabilities from an
    independent clean reference model. Sampling-time watermarked log probabilities
    are not an estimate of this measure. ``reference_logprobs`` is aligned with
    examples; each sequence must cover every scored generated token.
    """
    if len(examples) != len(generations):
        raise ValueError("examples and generations must have the same length")
    evaluator_label = "sandbox_command" if sandbox_command else (
        code_evaluator if isinstance(code_evaluator, str) else "callable" if callable(code_evaluator) else None)
    if reference_logprobs is not None and len(reference_logprobs) != len(examples):
        raise ValueError("reference_logprobs must align with examples")
    if isinstance(thinking_expected, bool):
        expected = [thinking_expected] * len(examples)
    else:
        if isinstance(thinking_expected, (str, bytes)):
            raise ValueError("thinking_expected must be a bool or aligned sequence of bools")
        expected = list(thinking_expected)
        if len(expected) != len(examples) or any(not isinstance(value, bool) for value in expected):
            raise ValueError("thinking_expected must be a bool or aligned sequence of bools")
    # A chat template may leave its opening <think> in the prompt. Preserve
    # generated artifacts and mark only this evaluator's local text copy, so
    # the legacy final-answer extractor can handle mixed prompt templates.
    adapted = ["<think>" + text if expect and "<think>" not in text and "</think>" not in text else text
               for expect, text in zip(expected, generations)]
    # The legacy evaluator executes APPS immediately. Keep all code datasets out
    # of that branch, then attach execution results only through explicit opt-in.
    routed = [replace(ex, dataset="code_diagnostics") if ex.metadata.get("task_type") == "code_generation" or ex.dataset in ("apps", "humaneval", "mbpp", "code", "codecontests") else ex for ex in examples]
    report = _legacy_quality(routed, adapted, thinking_expected=False, **kwargs)
    for ex, row in zip(examples, report["per_example"]):
        row["dataset"] = ex.dataset
    if sandbox_command is not None and code_evaluator is not None:
        raise ValueError("Use either sandbox_command or code_evaluator")
    if sandbox_command is not None:
        code_evaluator = SandboxCodeEvaluator(sandbox_command, timeout_seconds=code_timeout_seconds, memory_mb=code_memory_mb)
    else:
        code_evaluator = resolve_code_evaluator(code_evaluator,
            timeout_seconds=code_timeout_seconds, memory_mb=code_memory_mb)
    code_indices = [i for i, ex in enumerate(examples) if ex.metadata.get("task_type") == "code_generation" or ex.dataset in ("apps", "humaneval", "mbpp", "code", "codecontests")]
    evaluated = 0
    for i in code_indices:
        ex, row = examples[i], report["per_example"][i]
        # Preserve indentation in HumanEval continuation completions. The
        # general final-answer extractor strips whitespace for prose metrics.
        code_text = generations[i] if "<think>" not in generations[i] and "</think>" not in generations[i] and not expected[i] else row["final_text"]
        # Parse success is a syntax diagnostic, not pass@1 or task success.
        try:
            if not code_text.strip():
                raise SyntaxError("Empty or unfinished code answer")
            ast.parse(_program(ex, code_text) or _code_text(code_text))
            row["metrics"]["code_parse_success"] = 1.0
        except (SyntaxError, ValueError):
            row["metrics"]["code_parse_success"] = 0.0
        if not allow_code_execution:
            execution = {"status": "disabled", "reason": "Code execution requires explicit opt-in and an isolated evaluator"}
        elif row["missing_final_answer"]:
            execution = {"status": "ok", "pass_at_1": 0., "test_case_pass_rate": 0.,
                "passed_tests": 0, "executed": False, "failure": "missing_final_code_answer"}
        elif code_evaluator is None:
            execution = {"status": "unavailable", "reason": "Configure sandbox_command or an isolated code_evaluator"}
        else:
            try:
                execution = code_evaluator(ex, code_text)
            except (OSError, ValueError, RuntimeError) as exc:
                execution = {"status": "unavailable", "reason": str(exc)}
        row["code_execution"] = execution
        if execution.get("status") == "ok" and execution.get("pass_at_1") is not None:
            value = float(execution["pass_at_1"])
            if value not in (0.0, 1.0):
                raise ValueError("One-solution pass_at_1 must be 0 or 1")
            row["metrics"]["code_pass_at_1"] = value
            row["task_success"] = bool(value)
            if execution.get("test_case_pass_rate") is not None:
                rate = float(execution["test_case_pass_rate"])
                if not math.isfinite(rate) or not 0 <= rate <= 1:
                    raise ValueError("test_case_pass_rate must be between 0 and 1")
                row["metrics"]["code_test_case_pass_rate"] = rate
            evaluated += 1
    if code_indices:
        report["availability"]["code"] = {
            "status": "disabled" if not allow_code_execution else "ok" if evaluated == len(code_indices) else "partial" if evaluated else "unavailable",
            "evaluated_problems": evaluated, "total_problems": len(code_indices),
            "metric": "pass@1: one generated solution, all supplied reference tests must pass",
            "gold_test_policy": "Use provided reference tests unchanged; never derive or repair expected outputs from a reference solution",
        }
    aime_count = 0
    for ex, row in zip(examples, report["per_example"]):
        if ex.dataset != "aime":
            if ex.dataset == "mmlu" and "mmlu_accuracy_strict" in row["metrics"]:
                row["task_success"] = bool(row["metrics"]["mmlu_accuracy_strict"])
            if ex.dataset == "gsm8k" and "gsm8k_exact_match" in row["metrics"]:
                row["task_success"] = bool(row["metrics"]["gsm8k_exact_match"])
            if ex.dataset == "ifeval" and "ifeval_prompt_strict" in row["metrics"]:
                row["task_success"] = bool(row["metrics"]["ifeval_prompt_strict"])
            continue
        gold = ex.metadata.get("final_answer", ex.references[0] if ex.references else None)
        gold_value = extract_numeric_answer(str(gold)) if gold is not None else None
        if gold_value is not None:
            # Only explicitly boxed/final-marked AIME answers qualify. This
            # avoids crediting a number that happened to occur in reasoning.
            final = row["final_text"]
            marked = bool(re.search(r"\\boxed\{[^}]+\}|####\s+[-+]?\d", final))
            predicted = extract_numeric_answer(final) if marked else None
            value = float(predicted == gold_value) if predicted is not None else 0.0
            row["metrics"]["aime_exact_match"] = value
            row["task_success"] = bool(value)
            aime_count += 1
    if any(ex.dataset == "aime" for ex in examples):
        total = sum(ex.dataset == "aime" for ex in examples)
        report["availability"]["aime"] = {"status": "ok" if aime_count == total else "partial" if aime_count else "unavailable", "evaluated_problems": aime_count, "total_problems": total}
    ppl_total_nll = 0.0
    ppl_token_count = 0
    ppl_examples = 0
    ppl_eligible = sum(uses_reference_perplexity(ex.dataset) for ex in examples)
    for i, row in enumerate(report["per_example"]):
        if not uses_reference_perplexity(examples[i].dataset):
            row["reference_perplexity"] = {"status": "not_applicable", "perplexity": None,
                "reason": "This dataset uses its task metric rather than reference perplexity"}
            continue
        values = reference_logprobs[i] if reference_logprobs is not None else None
        if values is None:
            row["reference_perplexity"] = {"status": "unavailable", "perplexity": None, "reason": "Independent clean teacher-forced log probabilities were not supplied"}
            continue
        result = perplexity_from_logprobs(values)
        row["reference_perplexity"] = result
        if result["status"] in ("ok", "overflow"):
            ppl_examples += 1
            ppl_total_nll += result["negative_log_likelihood"]
            ppl_token_count += result["token_count"]
    # Reaggregate after new metrics. Every mean reports its true valid count.
    values_by_metric: dict[str, list[float]] = {}
    for row in report["per_example"]:
        for metric, value in row["metrics"].items():
            if isinstance(value, (int, float)) and math.isfinite(value):
                values_by_metric.setdefault(metric, []).append(float(value))
    for metric, values in values_by_metric.items():
        report["aggregate"][metric] = sum(values) / len(values)
        report["metric_counts"][metric] = len(values)
    for metric, relevant in (("code_pass_at_1", code_indices), ("code_test_case_pass_rate", code_indices), ("aime_exact_match", [ex for ex in examples if ex.dataset == "aime"])):
        if relevant:
            report["aggregate"].setdefault(metric, None)
            report["metric_counts"].setdefault(metric, 0)
    mean_nll = ppl_total_nll / ppl_token_count if ppl_token_count else None
    if ppl_eligible:
        report["aggregate"]["reference_perplexity"] = math.exp(mean_nll) if mean_nll is not None and mean_nll < 709 else None
        report["metric_counts"]["reference_perplexity"] = ppl_examples
    report["availability"]["reference_perplexity"] = {"status": "not_applicable" if not ppl_eligible else "ok" if ppl_examples == ppl_eligible else "partial" if ppl_examples else "unavailable", "evaluated_examples": ppl_examples, "total_examples": ppl_eligible, "token_count": ppl_token_count, "aggregation": "exp(total observed-token NLL / total scored tokens)", "overflow": mean_nll is not None and mean_nll >= 709}
    if any(ex.dataset == "writingbench" for ex in examples):
        report["availability"]["writingbench_judge"] = {"status": "unavailable", "reason": "No rubric judge was configured; lexical diagnostics are not WritingBench task scores"}
    report["protocol"].update(code_execution_opt_in=allow_code_execution, quality_routing="dataset name and explicit task metadata",
                              code_evaluator=evaluator_label, code_timeout_seconds=code_timeout_seconds,
                              code_memory_mb=code_memory_mb,
                              thinking_expected=thinking_expected if isinstance(thinking_expected, bool) else expected,
                              thinking_protocol="Per-example expectation; only local evaluator input is marked for unfinished implicit reasoning")
    return report
