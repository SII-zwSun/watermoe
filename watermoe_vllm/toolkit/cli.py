"""CLI for native generation, portable calibration and deployment matrices."""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys

from ..io import read_jsonl, write_json, write_jsonl
from .config import expand_matrix, load_config


def main(argv=None):
    root = Path(__file__).resolve().parents[2]
    for key, value in {"FLASHINFER_WORKSPACE_BASE": root / ".cache/flashinfer",
                       "XDG_CACHE_HOME": root / ".cache", "MPLCONFIGDIR": root / ".cache/matplotlib",
                       "TORCHINDUCTOR_CACHE_DIR": root / ".cache/inductor"}.items():
        os.environ.setdefault(key, str(value))
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    parser = argparse.ArgumentParser(prog="watermoe-toolkit", description="WaterMoE multi-algorithm production inference research toolkit")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("algorithms")
    sub.add_parser("datasets")
    sub.add_parser("doctor")
    for command in ("plan", "prepare", "run", "rescore", "matrix", "detect", "_phase"):
        p = sub.add_parser(command)
        p.add_argument("--config", type=Path, required=True)
        p.add_argument("--set", action="append", default=[], metavar="PATH=JSON")
        from ..spec_water import METHODS
        p.add_argument("-spec_water_algor", "--spec_water_algor", choices=METHODS)
        if command != "plan":
            p.add_argument("--output", type=Path, required=True)
        if command in ("run", "rescore", "matrix"):
            p.add_argument("--resume", action="store_true")
        if command == "rescore":
            p.add_argument("--generation-run", type=Path, required=True)
        if command == "run":
            p.add_argument("--dry-run", action="store_true")
        if command == "matrix":
            p.add_argument("--matrix", type=Path, required=True)
            p.add_argument("--execute", action="store_true")
        if command == "detect":
            p.add_argument("--input", type=Path, required=True, help="Generated candidate JSONL with exact prompt/generated token IDs")
        if command == "_phase":
            p.add_argument("--action", choices=("prepare", "generate", "evidence", "quality_evidence", "score", "hidden"), required=True)
            p.add_argument("--mode", choices=("clean", "watermarked"))
            p.add_argument("--split", choices=("test", "calibration"))
    p = sub.add_parser("calibrate")
    p.add_argument("--algorithm", required=True)
    p.add_argument("--input", type=Path, required=True, help="Independent clean score rows")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--target-fpr", type=float, default=.01)
    p = sub.add_parser("quality")
    p.add_argument("--dataset", required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--allow-code-execution", action="store_true")
    evaluator_options = p.add_mutually_exclusive_group()
    evaluator_options.add_argument("--code-evaluator", choices=("apps_subprocess",))
    evaluator_options.add_argument("--sandbox-command", help="JSON argument array with {program}, {python}, {directory} placeholders")
    p.add_argument("--code-timeout-seconds", type=float, default=120)
    p.add_argument("--code-memory-mb", type=int, default=2048)
    p = sub.add_parser("evaluate")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("evaluate-dynamic")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--target-fpr", type=float, default=.01)
    args = parser.parse_args(argv)
    try:
        if args.command == "algorithms":
            from .algorithms.registry import list_algorithms
            result = list_algorithms()
        elif args.command == "datasets":
            from .datasets import DATASETS
            from dataclasses import asdict
            result = [asdict(value) for value in DATASETS.values()]
        elif args.command == "doctor":
            packages = {}
            for name in ("watermoe-vllm", "vllm", "torch", "transformers", "numpy", "scipy", "sentence-transformers", "rouge-score"):
                try:
                    packages[name] = importlib.metadata.version(name)
                except importlib.metadata.PackageNotFoundError:
                    packages[name] = None
            result = {"python": sys.executable, "version": sys.version, "packages": packages,
                      "native_vllm_required": "0.19.1", "cuda_checked": False,
                      "note": "doctor does not initialize CUDA; GPU readiness is checked when an engine starts"}
        elif args.command == "calibrate":
            from .calibration import get_calibrator
            from .algorithms.registry import canonical_name
            result = get_calibrator(canonical_name(args.algorithm)).fit(read_jsonl(args.input), args.target_fpr)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            result.save(args.output)
            result = result.to_dict()
        elif args.command == "evaluate":
            from .calibration.base import CalibrationArtifact, evaluate_scores
            result = evaluate_scores(read_jsonl(args.input), CalibrationArtifact.load(args.calibration))
            write_json(args.output, result)
        elif args.command == "evaluate-dynamic":
            from .calibration.base import evaluate_dynamic_scores
            result = evaluate_dynamic_scores(read_jsonl(args.input), args.target_fpr)
            write_json(args.output, result)
        elif args.command == "quality":
            from ..data import DatasetExample
            from .datasets import canonical_dataset_name
            from .quality import evaluate_quality, preflight_code_quality
            name = canonical_dataset_name(args.dataset)
            rows = read_jsonl(args.input)
            rows = [row for row in rows if canonical_dataset_name(row["dataset"]) == name]
            if not rows:
                raise ValueError(f"No generation rows for {name}")
            code_options = {"allow_code_execution": args.allow_code_execution,
                "code_evaluator": args.code_evaluator,
                "sandbox_command": json.loads(args.sandbox_command) if args.sandbox_command else None,
                "code_timeout_seconds": args.code_timeout_seconds, "code_memory_mb": args.code_memory_mb}
            if args.allow_code_execution and name in ("apps", "codecontests"):
                preflight_code_quality(code_options)
            result = {}
            for mode in dict.fromkeys(row.get("mode", "unknown") for row in rows):
                selected = [row for row in rows if row.get("mode", "unknown") == mode]
                examples = [DatasetExample(row["id"], name, row["prompt"], row.get("references", []), row.get("metadata", {})) for row in selected]
                result[mode] = evaluate_quality(examples, [row["text"] for row in selected],
                    thinking_expected=[row.get("metadata", {}).get("thinking_expected", False) for row in selected],
                    **code_options)
                if (args.allow_code_execution and name in ("apps", "codecontests")
                        and result[mode]["availability"].get("code", {}).get("status") != "ok"):
                    write_json(args.output, result)
                    raise ValueError(f"{name}/{mode}: code evaluation unavailable or incomplete; inspect {args.output}")
            write_json(args.output, result)
        else:
            from . import runner
            overrides = list(args.set)
            if args.spec_water_algor is not None:
                overrides.append("spec_water_algor=" + json.dumps(args.spec_water_algor))
            config = load_config(args.config, overrides)
            if args.command == "plan":
                result = runner.plan(config)
            elif args.command == "run":
                result = runner.run(config, args.output, resume=args.resume, dry_run=args.dry_run)
            elif args.command == "rescore":
                result = runner.run(config, args.output, resume=args.resume, generation_run=args.generation_run)
            elif args.command == "matrix":
                plans = expand_matrix(config, json.loads(args.matrix.read_text()))
                args.output.mkdir(parents=True, exist_ok=True)
                result = []
                for entry in plans:
                    try:
                        outcome = runner.run(entry["config"], args.output / entry["name"], resume=args.resume, dry_run=not args.execute)
                    except (ValueError, RuntimeError, ImportError, OSError) as exc:
                        outcome = {"status": "failed", "error": str(exc)}
                    result.append({"name": entry["name"], **outcome})
                    write_json(args.output / "matrix.json", result)
            elif args.command == "detect":
                result = runner.detect_rows(config, read_jsonl(args.input))
                write_jsonl(args.output, result)
                result = {"score_rows": len(result), "output": str(args.output)}
            else:
                action = "prepare" if args.command == "prepare" else args.action
                if action == "prepare":
                    runner.prepare(config, args.output, split=getattr(args, "split", None))
                elif action == "generate":
                    if args.mode is None or args.split is None:
                        raise ValueError("generate phase needs --mode and --split")
                    runner.generate_phase(config, args.output, mode=args.mode, split=args.split)
                elif action == "evidence":
                    if args.mode is None:
                        raise ValueError("evidence phase needs --mode")
                    runner.evidence_phase(config, args.output, mode=args.mode, split=args.split)
                elif action == "score":
                    runner.score_phase(config, args.output, split=args.split)
                elif action == "quality_evidence":
                    runner.quality_evidence_phase(config, args.output)
                elif action == "hidden":
                    runner.hidden_phase(config, args.output)
                result = {"status": "complete", "phase": action}
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, RuntimeError, ImportError, FileNotFoundError, KeyError, TypeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
