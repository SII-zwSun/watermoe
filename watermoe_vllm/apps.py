"""APPS pass@1 using pinned upstream tests/comparison code in child processes."""
from __future__ import annotations

import hashlib
import importlib.util
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
_BUNDLED = Path(__file__).with_name("_vendor") / "apps"
VENDOR = _BUNDLED
UPSTREAM = "https://github.com/hendrycks/apps"
EVALUATION_PROTOCOL = "watermoe-apps-2"


def validate_code_limits(timeout_seconds, memory_mb):
    if (isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds) or timeout_seconds <= 0):
        raise ValueError("Code timeout must be finite and positive")
    if isinstance(memory_mb, bool) or not isinstance(memory_mb, int) or memory_mb <= 0:
        raise ValueError("Code memory_mb must be a positive integer")


def apps_tests_error(tests):
    """Validate gold tests without executing solutions or changing expected outputs."""
    if not isinstance(tests, dict):
        return "APPS input_output tests are missing or are not an object"
    inputs, outputs = tests.get("inputs"), tests.get("outputs")
    if not isinstance(inputs, list) or not inputs or not isinstance(outputs, list) or len(inputs) != len(outputs):
        return "APPS inputs/outputs must be nonempty lists of equal length"
    function = tests.get("fn_name")
    if function is not None:
        if not isinstance(function, str) or not function.isidentifier():
            return "APPS fn_name must be an identifier or null"
        if any(not isinstance(value, list) for value in inputs):
            return "APPS call-based inputs must be argument lists"
    else:
        def text_case(value):
            return isinstance(value, str) or isinstance(value, list) and all(isinstance(v, str) for v in value)
        if not all(text_case(value) for value in inputs + outputs):
            return "APPS stdin inputs/outputs must be strings or lists of strings"
    return None


def evaluator_status():
    try:
        if os.name != "posix" or importlib.util.find_spec("resource") is None:
            raise ValueError("APPS subprocess evaluation requires POSIX resource limits")
        manifest = json.loads((VENDOR / "manifest.json").read_text())
        for entry in manifest["files"]:
            if hashlib.sha256((VENDOR / entry["path"]).read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError(f"APPS evaluator hash mismatch: {entry['path']}")
        if importlib.util.find_spec("numpy") is None:
            raise ValueError("numpy is required by the upstream APPS evaluator")
        return {"status": "ok", "source": UPSTREAM, "commit": manifest["commit"],
                "protocol": EVALUATION_PROTOCOL, "python": sys.version.split()[0], "numpy": version("numpy"),
                "comparison_policy": "pinned upstream APPS output comparison, including numeric tolerance and fallback comparisons",
                "extraction_policy": "first Python/py/unlabelled fenced block, otherwise complete input text",
                "runtime_adapter": "stdlib ModuleType+exec; stdin scripts use fresh __main__ globals and text/byte input streams",
                "runtime_adapter_sha256": hashlib.sha256(Path(__file__).with_name("apps_worker.py").read_bytes()).hexdigest(),
                "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        return {"status": "unavailable", "reason": str(exc), "source": UPSTREAM}


def extract_code(text):
    blocks = re.findall(r"```([^\n`]*)\n(.*?)```", text, flags=re.DOTALL)
    python = [body for language, body in blocks if language.strip().lower() in ("python", "python3", "py", "")]
    # Deterministic extraction; never choose a block using reference tests.
    return (python[0] if python else text).strip()


def _log_tail(directory):
    try:
        with (directory / "worker.log").open("rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 4000))
            return stream.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def stop_code_worker(child):
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass  # The process can exit between the wait timeout and killpg.
    child.wait()


def collect_apps_result(directory, returncode, status, total, *, timed_out=False):
    """Require a coherent worker result; evaluator failures are never zero scores."""
    result = directory / "result.json"
    try:
        state = json.loads((directory / "result.state.json").read_text())
        ready = state == {"protocol": EVALUATION_PROTOCOL, "phase": "executing_solution"}
    except (OSError, ValueError):
        ready = False
    common = {"evaluator": status, "total_tests": total}
    if timed_out or not result.is_file():
        if ready:
            return dict(common, status="ok", pass_at_1=0., test_case_pass_rate=0., passed_tests=0,
                returned_test_results=0, failure="problem_timeout" if timed_out else "worker_terminated",
                returncode=returncode, diagnostics=_log_tail(directory))
        return dict(common, status="unavailable", reason="Evaluator failed before solution execution",
            returncode=returncode, diagnostics=_log_tail(directory))
    try:
        report = json.loads(result.read_text())
        if not isinstance(report, dict) or report.get("protocol") != EVALUATION_PROTOCOL:
            raise ValueError("Missing or incompatible evaluator protocol")
        if report.get("status") == "unavailable":
            if not isinstance(report.get("reason"), str):
                raise ValueError("Evaluator failure must include a reason")
            return dict(common, status="unavailable", reason=report["reason"], diagnostics=_log_tail(directory))
        elif report.get("status") == "ok":
            passed, returned = report.get("passed_tests"), report.get("returned_test_results")
            if (type(report.get("total_tests")) is not int or report["total_tests"] != total
                    or type(passed) is not int or type(returned) is not int
                    or not 0 <= passed <= returned <= total):
                raise ValueError("Inconsistent test counts")
            rate, success = report.get("test_case_pass_rate"), report.get("pass_at_1")
            if (isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate)
                    or not math.isclose(rate, passed / total, rel_tol=0, abs_tol=1e-12)
                    or isinstance(success, bool) or not isinstance(success, (int, float))
                    or success != float(passed == returned == total)):
                raise ValueError("Inconsistent pass@1 or test-case pass rate")
        else:
            raise ValueError("Unknown evaluator status")
        return dict(report, evaluator=status)
    except (OSError, ValueError, TypeError) as exc:
        return dict(common, status="unavailable", reason=f"Invalid evaluator result: {exc}",
            returncode=returncode, diagnostics=_log_tail(directory))


def evaluate_apps(example, text, *, timeout_seconds=120, memory_mb=2048):
    validate_code_limits(timeout_seconds, memory_mb)
    tests = example.metadata.get("input_output")
    error = apps_tests_error(tests)
    if error:
        return {"status": "unavailable", "reason": error}
    status = evaluator_status()
    if status["status"] != "ok":
        return status
    code = extract_code(text)
    total = len(tests["inputs"])
    if not code:
        return {"status": "ok", "pass_at_1": 0.0, "test_case_pass_rate": 0.0,
                "passed_tests": 0, "total_tests": total, "returned_test_results": 0,
                "failure": "empty_solution", "evaluator": status}
    with tempfile.TemporaryDirectory(prefix="watermoe-apps-") as temporary:
        directory = Path(temporary)
        request, result = directory / "request.json", directory / "result.json"
        request.write_text(json.dumps({"code": code, "tests": tests, "memory_mb": memory_mb,
                                       "timeout_seconds": timeout_seconds}))
        # Keep the interpreter's dependency environment, without credentials or
        # GPU visibility. The upstream guard is not an OS security sandbox.
        env = {k: v for k, v in os.environ.items() if k in ("PATH", "LD_LIBRARY_PATH", "LANG", "LC_ALL")}
        env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   CUDA_VISIBLE_DEVICES="", HOME=temporary, TMPDIR=temporary)
        with (directory / "worker.log").open("w") as log:
            try:
                child = subprocess.Popen([sys.executable, "-I", str(Path(__file__).with_name("apps_worker.py")),
                                          str(request), str(result), str(VENDOR)], cwd=directory,
                                         stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            except OSError as exc:
                return {"status": "unavailable", "reason": f"Cannot start evaluator: {exc}", "evaluator": status}
            try:
                child.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                stop_code_worker(child)
                return collect_apps_result(directory, child.returncode, status, total, timed_out=True)
        return collect_apps_result(directory, child.returncode, status, total)
