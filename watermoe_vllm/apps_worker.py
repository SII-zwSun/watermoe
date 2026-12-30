"""Standalone, isolated-interpreter entry point; never import GPU dependencies."""
import contextlib
import importlib.util
import io
import json
import math
from pathlib import Path
import resource
import sys
import types


EVALUATION_PROTOCOL = "watermoe-apps-2"


def execute(request, result_path, vendor):
    limit = request["memory_mb"] * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    resource.setrlimit(resource.RLIMIT_FSIZE, (8 * 1024 * 1024, 8 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    cpu = max(1, math.ceil(request["timeout_seconds"]))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    # The upstream harness uses only this one pyext API. A stdlib equivalent
    # avoids the abandoned package's inspect.getargspec issues on Python 3.12.
    class RuntimeModule:
        @staticmethod
        def from_string(name, description, source):
            module = types.ModuleType(name, description)
            if request["tests"].get("fn_name") is None:
                # The upstream stdin wrapper nests the program in code() and
                # names its module tmp_sol. That skips __main__ guards and
                # changes Python global scope. Execute the original script
                # with fresh globals for every case, keeping upstream judging.
                program = compile(request["code"], "<apps_solution>", "exec")

                def code():
                    script = types.ModuleType("__main__")
                    script.__file__ = "<apps_solution>"
                    previous = sys.modules.get("__main__")
                    sys.modules["__main__"] = script
                    try:
                        exec(program, script.__dict__)
                    finally:
                        sys.modules["__main__"] = previous

                module.code = code
            else:
                # Keep upstream implicit imports but compile the original
                # program separately so __future__ imports remain legal.
                prefix = source[:-len(request["code"])]
                sys.modules[name] = module
                exec(compile(prefix, "<apps_prelude>", "exec"), module.__dict__)
                exec(compile(request["code"], "<apps_solution>", "exec"), module.__dict__)
            return module
    shim = types.ModuleType("pyext")
    shim.RuntimeModule = RuntimeModule
    sys.modules["pyext"] = shim
    spec = importlib.util.spec_from_file_location("official_apps_testing_util", vendor / "testing_util.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)

    def call_script(method, inputs):
        if isinstance(inputs, list):
            inputs = "\n".join(inputs)
        # Real text/byte streams support readline(), iteration and .buffer
        # without the upstream mock's repeated-read and StringIO limitations.
        stream = io.TextIOWrapper(io.BytesIO(inputs.encode("utf-8")), encoding="utf-8")
        with evaluator.patch("builtins.open", evaluator.mock_open(read_data=inputs)), evaluator.patch("sys.stdin", stream):
            try:
                return method()
            except SystemExit as exc:
                if exc.code not in (None, 0):
                    raise RuntimeError(f"Solution exited with status {exc.code}")

    evaluator.call_method = call_script

    class OutputStream(io.TextIOWrapper):
        def close(self):
            pass  # A solution closing stdout must not discard captured output.

    class Capturing(list):
        def __enter__(self):
            self.previous = sys.stdout
            self.stream = OutputStream(io.BytesIO(), encoding="utf-8", write_through=True)
            sys.stdout = self.stream
            return self

        def __exit__(self, *exception):
            sys.stdout = self.previous
            self.stream.flush()
            self.extend(self.stream.buffer.getvalue().decode("utf-8", errors="replace").splitlines())

    evaluator.Capturing = Capturing
    tests = request["tests"]
    total = len(tests["inputs"])
    result_path.with_suffix(".state.json").write_text(json.dumps({"protocol": EVALUATION_PROTOCOL, "phase": "executing_solution"}))
    try:
        # The upstream harness logs some failures to stdout. Keep the result
        # channel separate from arbitrary solution output.
        with contextlib.redirect_stdout(sys.stderr):
            values = evaluator.run_test(problem={"input_output": tests}, test=request["code"], debug=False)
        passed = sum(1 for value in values if value == True)
        report = {"status": "ok", "pass_at_1": float(len(values) == total and passed == total),
                  "test_case_pass_rate": passed / total, "passed_tests": passed,
                  "total_tests": total, "returned_test_results": len(values)}
    except BaseException as exc:
        report = {"status": "ok", "pass_at_1": 0.0, "test_case_pass_rate": 0.0,
                  "passed_tests": 0, "total_tests": total, "returned_test_results": 0, "failure": type(exc).__name__,
                  "error": str(exc)[:500]}
    return report


def main():
    request_path, result_path, vendor = map(Path, sys.argv[1:])
    try:
        request = json.loads(request_path.read_text())
        report = execute(request, result_path, vendor)
    except BaseException as exc:
        report = {"status": "unavailable", "reason": f"Evaluator setup failure: {type(exc).__name__}: {str(exc)[:500]}"}
    report["protocol"] = EVALUATION_PROTOCOL
    result_path.write_text(json.dumps(report))


if __name__ == "__main__":
    main()
