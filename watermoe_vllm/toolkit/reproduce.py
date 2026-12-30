"""One configurable entry point for reproduction, generation and evaluation."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import csv
from dataclasses import asdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from ..data import DatasetExample, _records
from ..io import read_jsonl, write_json, write_jsonl
from .algorithms.registry import canonical_name, create_watermark
from .config import DEFAULTS, fingerprint, merge, validate, deployment_assets, algorithm_assets, library_versions
from .datasets import DATASETS, canonical_dataset_name, load_dataset, _extended_example, _reference_list

ROOT = Path(__file__).resolve().parents[2]


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_path(name, profile, dataset_root, override=None):
    if override:
        return Path(override).expanduser().resolve()
    candidates = [Path(dataset_root) / value for value in profile["paths"]]
    if name in ("apps", "codecontests"):
        candidates.append(ROOT / "data" / name / "test.jsonl")
    for path in candidates:
        if path.exists():
            return path.resolve()
    raise FileNotFoundError(f"Missing {name}: supply --dataset-path FILE; tried {candidates}")


def read_examples(name, source):
    if name == "aime":
        # Historical exports can reuse a year/problem ID across AIME I/II.
        # Preserve the original ID and identify source rows unambiguously;
        # selection still deduplicates complete prompt tokens.
        result = []
        for i, row in enumerate(_records(source)):
            if "prompt" in row and ("metadata" in row or "references" in row):
                example = DatasetExample(str(row.get("id", i)), name, row["prompt"],
                    _reference_list(row.get("references")), dict(row.get("metadata", {})))
                example.metadata.setdefault("use_chat_template", True)
            else:
                example = _extended_example(name, row, i, source)
            example.metadata["source_id"] = example.id
            example.id = f"aime:{example.id}:{i}"
            result.append(example)
        return result
    if name == "mmlu" and source.is_dir():
        result = []
        for path in sorted(source.glob("*.csv")):
            with path.open(newline="", encoding="utf-8") as stream:
                for i, row in enumerate(csv.reader(stream)):
                    if len(row) != 6:
                        raise ValueError(f"Expected question, four choices, answer in {path}:{i+1}")
                    raw = {"id": f"{path.stem}:{i}", "question": row[0], "choices": row[1:5], "answer": row[5]}
                    result.append(_extended_example(name, raw, i, path))
        return result
    return load_dataset(name, path=source)


def require_quality(name, report, count):
    """Do not publish an accuracy/PPL result with missing primary metrics."""
    if report.get("num_examples") != count:
        raise ValueError(f"{name}: quality example count is incomplete")
    if DATASETS[name].task_type == "code_generation":
        available = report["availability"].get("code", {}).get("status") == "ok"
    elif name == "ifeval":
        available = report["availability"].get("ifeval", {}).get("status") == "ok"
    elif name in ("c4", "writingbench"):
        available = report["availability"]["reference_perplexity"]["status"] == "ok"
    elif name in ("gsm8k", "mmlu", "aime"):
        metric = {"gsm8k": "gsm8k_exact_match", "mmlu": "mmlu_accuracy_strict", "aime": "aime_exact_match"}[name]
        available = report["metric_counts"].get(metric) == count
    else:
        available = (report["availability"].get("rouge", {}).get("status") == "ok"
                     and report["metric_counts"].get("rougeL") == count)
    if not available:
        raise ValueError(f"{name}: primary quality metric unavailable/incomplete; check labels, tests and evaluator dependencies")


def select_examples(examples, tokenizer, sampling, max_model_len, count, seed, forbidden=()):
    from .tokenization import tokenize_example
    from .quality import _program
    from ..apps import apps_tests_error
    eligible, seen = [], set()
    counts = {"source": len(examples), "duplicate_prompt": 0, "overlength": 0,
              "missing_tests": 0, "file_io": 0, "calibration_overlap": 0}
    for example in examples:
        if example.dataset in ("apps", "codecontests"):
            if apps_tests_error(example.metadata.get("input_output")):
                counts["missing_tests"] += 1
                continue
            if example.dataset == "codecontests" and any(example.metadata.get(key) for key in ("input_file", "output_file")):
                counts["file_io"] += 1
                continue
        elif DATASETS[example.dataset].task_type == "code_generation" and _program(example, "pass") is None:
            counts["missing_tests"] += 1
            continue
        ids = tokenize_example(example, tokenizer)
        key = fingerprint(ids)
        if key in seen:
            counts["duplicate_prompt"] += 1
            continue
        seen.add(key)
        if key in forbidden:
            counts["calibration_overlap"] += 1
            continue
        if len(ids) + sampling["max_tokens"] + 1 > max_model_len:
            counts["overlength"] += 1
            continue
        eligible.append(example)
    if len(eligible) < count:
        raise ValueError(f"Need {count} distinct eligible examples, found {len(eligible)}; filtering={counts}")
    selected = random.Random(seed).sample(eligible, count)
    return selected, {**counts, "eligible": len(eligible), "selected": count, "ids": [x.id for x in selected]}


def build_config(args, output):
    from .tokenization import load_tokenizer, tokenizer_identity
    from .calibration.base import CalibrationArtifact
    name = canonical_dataset_name(args.dataset or ("c4" if args.action == "calibrate" else ""))
    selection = getattr(args, "spec_water_algor", None)
    algorithm = canonical_name("spec_water" if selection is not None else args.algorithm or "watermoe")
    profile_path = Path(args.dataset_config or ROOT / "configs/datasets" / name / "config.json")
    parameters_path = Path(args.algorithm_config or ROOT / "configs/algorithms" / algorithm / "config.json")
    profile = json.loads(profile_path.read_text())
    parameters = json.loads(parameters_path.read_text())
    if selection is not None:
        parameters["algorithm"] = selection
    if parameters.get("embedder") and args.embedder:
        parameters["embedder"] = str(Path(args.embedder).expanduser().resolve())
    if args.embedding_path:
        parameters["embedding_path"] = str(Path(args.embedding_path).expanduser().resolve())
    parameters = create_watermark(algorithm, parameters).config
    if not args.model:
        raise ValueError("Set MODEL=/path/to/model or pass --model")
    model = str(Path(args.model).expanduser().resolve())
    sampling = {"temperature": 1., "top_p": 1., "top_k": 0, **profile["sampling"]}
    if args.max_tokens is not None:
        sampling["max_tokens"] = args.max_tokens
    if args.min_tokens is not None:
        sampling["min_tokens"] = args.min_tokens
    max_len = args.max_model_len or profile["max_model_len"]
    backend = args.backend or ("hf" if algorithm == "watermark_tradeoff" else "vllm")
    engine = {"dtype": args.dtype, "max_model_len": max_len, "enforce_eager": True, "enable_prefix_caching": False}
    if backend == "vllm":
        engine.update(tensor_parallel_size=args.tp, pipeline_parallel_size=1, data_parallel_size=1,
            distributed_executor_backend="mp", max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=8192, gpu_memory_utilization=.9, enable_chunked_prefill=True,
            disable_custom_all_reduce=True, enable_expert_parallel=False, moe_backend="triton")
    elif args.device:
        engine["device"] = args.device
    else:
        engine["device_map"] = "auto"
    deployment = {"backend": backend, "model": model, "model_family": args.model_family,
                  "batch_size": args.batch_size, "engine": engine}
    generation = dict(deployment, sampling=sampling)
    if algorithm in ("watermark_tradeoff", "spec_water"):
        if not args.draft_model:
            raise ValueError("watermark_tradeoff requires --draft-model with a compatible tokenizer")
        generation.update(draft={"model": str(Path(args.draft_model).expanduser().resolve()),
            "engine": {"dtype": args.dtype} if algorithm == "spec_water" else dict(engine)},
            speculative={"enabled": True, "method": "tradeoff", "num_tokens": 5})
    artifact = str(Path(args.calibration).expanduser().resolve()) if args.calibration else None
    protocol = args.protocol or ("fixed" if artifact or args.action == "calibrate" else "dynamic")
    if args.action == "calibrate" and protocol != "fixed":
        raise ValueError("calibrate produces a fixed independent threshold")
    if protocol == "fixed" and not artifact and args.action != "calibrate":
        raise ValueError("Fixed evaluation requires --calibration; run calibrate first")
    count = args.samples if args.samples is not None else (1000 if args.action == "calibrate" else profile["samples"])
    if count < 1:
        raise ValueError("--samples must be positive")
    quality = {"enabled": True, "reference_logprobs": True}
    if DATASETS[name].task_type == "code_generation":
        quality.update(allow_code_execution=True, code_timeout_seconds=120, code_memory_mb=2048)
        if name in ("apps", "codecontests"):
            quality["code_evaluator"] = "apps_subprocess"
        else:
            quality["sandbox_command"] = ["{python}", "-I", "{program}"]
    if name == "ifeval":
        from ..quality import _load_ifeval
        _load_ifeval("instruction_following_eval.evaluation_lib")
    selected_path = output / "selected.jsonl"
    spec = {"name": name, "path": str(selected_path), "limit": count, "sampling": sampling}
    calibration = {"protocol": protocol, "target_fpr": args.target_fpr, "artifact": artifact,
                   "datasets": [spec] if args.action == "calibrate" else []}
    config = validate(merge(DEFAULTS, {"algorithm": {"name": algorithm, "config": parameters},
        "seed": args.seed, "generation": generation, "detection": deployment, "datasets": [spec],
        "calibration": calibration, "quality": quality}))
    from .runner import plan
    planned = plan(config)
    if planned["issues"]:
        raise ValueError("; ".join(planned["issues"]))
    tokenizer = load_tokenizer(config["generation"])
    forbidden = set()
    if artifact:
        from .config import detector_identity
        frozen = CalibrationArtifact.load(artifact)
        identity = detector_identity(config, tokenizer_identity(tokenizer))
        if (frozen.algorithm_fingerprint != create_watermark(**config["algorithm"]).fingerprint
                or frozen.detector_fingerprint != identity["fingerprint"]
                or frozen.tokenizer_fingerprint != tokenizer_identity(tokenizer)):
            raise ValueError("Calibration does not match algorithm/model/precision/TP/batch/tokenizer")
        if frozen.target_fpr != args.target_fpr:
            raise ValueError("--target-fpr must match the frozen artifact")
        forbidden.update(frozen.prompt_hashes)
        planned["reused_calibration"] = {"path": artifact, "sha256": file_hash(artifact),
            "artifact_id": frozen.artifact_id, "threshold": frozen.threshold, "detector_identity": identity}
    source = source_path(name, profile, args.dataset_root, args.dataset_path)
    selected, manifest = select_examples(read_examples(name, source), tokenizer, sampling,
        max_len, count, args.seed, forbidden)
    if name not in ("c4", "writingbench") and DATASETS[name].task_type != "code_generation":
        from .quality import evaluate_quality
        # Empty predictions still have defined zero task scores. Check gold
        # labels/references and evaluator dependencies before loading the LLM.
        require_quality(name, evaluate_quality(selected, [""] * count), count)
    hashes = {str(path.relative_to(source)): file_hash(path) for path in sorted(source.glob("*.csv"))} if source.is_dir() else file_hash(source)
    manifest.update(dataset=name, source=str(source), source_hashes=hashes, seed=args.seed,
        sampling=sampling, tokenizer_fingerprint=tokenizer_identity(tokenizer),
        algorithm_config_sha256=file_hash(parameters_path), dataset_config_sha256=file_hash(profile_path))
    previous = output / "resolved_config.json"
    if previous.exists():
        if not args.resume:
            raise ValueError("Output already exists; use --resume or a new --output")
        if json.loads(previous.read_text()) != config or json.loads((output / "selection.json").read_text()) != manifest:
            raise ValueError("Configuration/data changed; use a new --output")
    write_jsonl(selected_path, [asdict(example) for example in selected])
    write_json(output / "selection.json", manifest)
    write_json(previous, config)
    write_json(output / "plan.json", planned)
    return config


def run_stage(config, output, action, mode=None, split=None, *, resume=True):
    """Use the shared CLI phases and the same hash-checked resume markers."""
    from .runner import _phase_files, _hash_files
    inputs, outputs = _phase_files(output, action, mode, split)
    algorithm = create_watermark(**config["algorithm"])
    assets = {"generation": deployment_assets(config["generation"]), "detection": deployment_assets(config["detection"]),
              "algorithm": algorithm_assets(algorithm.config), "libraries": library_versions()}
    if config["generation"].get("draft"):
        assets["draft"] = deployment_assets(config["generation"]["draft"])
    label = ".".join(x for x in (action, split, mode) if x)
    marker = output / f"{label}.done.json"
    key = fingerprint({"config": config, "assets": assets, "inputs": _hash_files(inputs)})
    previous = json.loads(marker.read_text()) if marker.exists() else {}
    if action != "prepare" and resume and previous.get("phase_fingerprint") == key and previous.get("outputs") == _hash_files(outputs):
        return
    command = [sys.executable, "-m", "watermoe_vllm.toolkit", "_phase", "--config",
               str(output / "resolved_config.json"), "--output", str(output), "--action", action]
    if mode:
        command += ["--mode", mode]
    if split:
        command += ["--split", split]
    log = output / f"{label}.log"
    if log.exists():
        log.rename(output / f"{label}.previous-{time.time_ns()}.log")
    print(f"[{label}] {log}", flush=True)
    with log.open("w") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=dict(os.environ))
    if result.returncode:
        raise RuntimeError(f"{label} failed; inspect {log}; resume with the same configuration")
    write_json(marker, {"phase_fingerprint": key, "outputs": _hash_files(outputs)})


def ensure_generation_files(output):
    for part, modes in (("test", ("clean", "watermarked")), ("calibration", ("clean",))):
        for mode in modes:
            path = output / f"generation.{part}.{mode}.jsonl"
            if not path.exists():
                write_jsonl(path, [])


def calibrate(config, output, resume):
    from .calibration import get_calibrator
    run_stage(config, output, "prepare", split="calibration")
    ensure_generation_files(output)
    run_stage(config, output, "generate", "clean", "calibration", resume=resume)
    algorithm = create_watermark(**config["algorithm"])
    for mode in algorithm.detection_requirements.evidence_modes:
        run_stage(config, output, "evidence", mode, "calibration", resume=resume)
    run_stage(config, output, "score", split="calibration", resume=resume)
    artifact = get_calibrator(algorithm.name).fit(read_jsonl(output / "scores.jsonl"), config["calibration"]["target_fpr"])
    artifact.save(output / "calibration.json")
    return {"status": "complete", "calibration": str(output / "calibration.json"), "threshold": artifact.threshold,
            "artifact_id": artifact.artifact_id, "calibration_count": artifact.calibration_count}


def detect(config, output, mode, calibration=None):
    from .calibration.base import CalibrationArtifact, evaluate_scores, evaluate_dynamic_scores
    if mode != "both" and not (calibration or config["calibration"]["artifact"]):
        raise ValueError("Single-mode TPR/FPR evaluation requires --calibration")
    work = output / ("detect_" + mode)
    work.mkdir(exist_ok=True)
    config = copy.deepcopy(config)
    if calibration:
        config["calibration"].update(protocol="fixed", artifact=str(Path(calibration).resolve()), datasets=[])
    write_json(work / "resolved_config.json", validate(config))
    for source_mode in ("clean", "watermarked"):
        selected = read_jsonl(output / f"generation.test.{source_mode}.jsonl") if mode in (source_mode, "both") else []
        if mode in (source_mode, "both") and not selected:
            raise ValueError(f"No {source_mode} generations; run generate --mode {source_mode} first")
        algorithm = create_watermark(**config["algorithm"])
        if any(row["algorithm_fingerprint"] != algorithm.fingerprint for row in selected):
            raise ValueError("Generated texts use different algorithm parameters")
        write_jsonl(work / f"generation.test.{source_mode}.jsonl", selected)
    ensure_generation_files(work)
    if config["calibration"]["artifact"]:
        from .config import detector_identity
        frozen = CalibrationArtifact.load(config["calibration"]["artifact"])
        rows = read_jsonl(work / "generation.test.clean.jsonl") + read_jsonl(work / "generation.test.watermarked.jsonl")
        tokenizer_fp = rows[0]["tokenizer_fingerprint"]
        identity = detector_identity(config, tokenizer_fp)
        if (any(row["tokenizer_fingerprint"] != tokenizer_fp for row in rows)
                or frozen.tokenizer_fingerprint != tokenizer_fp
                or frozen.algorithm_fingerprint != algorithm.fingerprint
                or frozen.detector_fingerprint != identity["fingerprint"]):
            raise ValueError("Frozen calibration does not match this detector/algorithm/tokenizer")
    for evidence_mode in algorithm.detection_requirements.evidence_modes:
        run_stage(config, work, "evidence", evidence_mode, "test")
    run_stage(config, work, "score", split="test")
    rows = read_jsonl(work / "scores.jsonl")
    if config["calibration"]["artifact"]:
        result = evaluate_scores(rows, CalibrationArtifact.load(config["calibration"]["artifact"]))
    else:
        result = evaluate_dynamic_scores(rows, config["calibration"]["target_fpr"])
    write_json(output / f"detection.{mode}.json", result)
    return result


def quality(config, output):
    from .quality import evaluate_quality, uses_reference_perplexity
    name = config["datasets"][0]["name"]
    ensure_generation_files(output)
    if uses_reference_perplexity(name):
        run_stage(config, output, "evidence", "clean")
    evidence_path = output / "evidence.clean.jsonl"
    evidence = {x["candidate_fingerprint"]: x["logprobs"] for x in read_jsonl(evidence_path)} if evidence_path.exists() else {}
    result = {}
    for mode in ("clean", "watermarked"):
        rows = read_jsonl(output / f"generation.test.{mode}.jsonl")
        if not rows:
            continue
        examples = [DatasetExample(x["id"], name, x["prompt"], x["references"], x["metadata"]) for x in rows]
        report = evaluate_quality(examples, [x["text"] for x in rows],
            reference_logprobs=[evidence.get(fingerprint(x)) for x in rows] if uses_reference_perplexity(name) else None,
            thinking_expected=[x["metadata"].get("thinking_expected", False) for x in rows],
            **{k: v for k, v in config["quality"].items() if k not in ("enabled", "reference_logprobs", "reference_deployment", "reference_prompt_format", "thinking_expected")})
        result[mode] = report
        try:
            require_quality(name, report, len(rows))
        except ValueError:
            write_json(output / "quality.json", result)
            raise
    if not result:
        raise ValueError("No generated texts for quality evaluation")
    write_json(output / "quality.json", result)
    return {mode: value["aggregate"] for mode, value in result.items()}


@contextmanager
def output_lock(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".reproduce.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"Another task is using {output}")
        yield


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "generate", "calibrate", "detect", "quality"))
    parser.add_argument("--algorithm")
    from ..spec_water import METHODS
    parser.add_argument("-spec_water_algor", "--spec_water_algor", choices=METHODS)
    parser.add_argument("--dataset")
    parser.add_argument("--model", default=os.environ.get("MODEL"))
    parser.add_argument("--dataset-root", default=os.environ.get("DATASET_ROOT", str(ROOT / "data")))
    parser.add_argument("--dataset-path")
    parser.add_argument("--algorithm-config")
    parser.add_argument("--dataset-config")
    parser.add_argument("--model-family", default="qwen3_moe")
    parser.add_argument("--backend", choices=("vllm", "hf"))
    parser.add_argument("--device")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--draft-model")
    parser.add_argument("--embedder")
    parser.add_argument("--embedding-path")
    parser.add_argument("--samples", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--tp", "--gpus-per-job", type=int, default=2)
    parser.add_argument("--devices")
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--min-tokens", type=int)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--protocol", choices=("dynamic", "fixed"))
    parser.add_argument("--target-fpr", type=float, default=.01)
    parser.add_argument("--calibration")
    parser.add_argument("--mode", choices=("both", "clean", "watermarked"), default="both")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.tp < 1 or args.max_num_seqs < 1:
            raise ValueError("--tp and --max-num-seqs must be positive")
        if args.devices:
            from .benchmark import device_groups
            device_groups(args.devices, 1, os.environ.get("CUDA_VISIBLE_DEVICES"))
            os.environ["CUDA_VISIBLE_DEVICES"] = args.devices
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        os.environ.setdefault("VLLM_PLUGINS", "watermoe")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        for key, value in {"MPLCONFIGDIR": ROOT / ".cache/matplotlib", "XDG_CACHE_HOME": ROOT / ".cache",
            "FLASHINFER_WORKSPACE_BASE": ROOT / ".cache/flashinfer", "TORCHINDUCTOR_CACHE_DIR": ROOT / ".cache/inductor"}.items():
            os.environ.setdefault(key, str(value))
        output = args.run or args.output
        if output is None:
            if args.action in ("detect", "quality"):
                raise ValueError("Pass --run pointing to a generated experiment")
            output = ROOT / "outputs" / (args.spec_water_algor or args.algorithm or "watermoe") / (args.dataset or "c4")
        output = output.expanduser().resolve()
        with output_lock(output):
            if args.action in ("detect", "quality"):
                config = json.loads((output / "resolved_config.json").read_text())
                if args.algorithm and canonical_name(args.algorithm) != config["algorithm"]["name"]:
                    raise ValueError("--algorithm differs from the saved run")
                if args.spec_water_algor and args.spec_water_algor != config["algorithm"]["config"].get("algorithm", "none"):
                    raise ValueError("--spec_water_algor differs from the saved run")
                if args.dataset and canonical_dataset_name(args.dataset) != config["datasets"][0]["name"]:
                    raise ValueError("--dataset differs from the saved run")
                if args.plan_only:
                    result = {"status": "planned", "action": args.action, "output": str(output)}
                else:
                    result = detect(config, output, args.mode, args.calibration) if args.action == "detect" else quality(config, output)
            else:
                config = build_config(args, output)
                if args.plan_only:
                    result = {"status": "planned", "output": str(output), "config": config}
                elif args.action == "calibrate":
                    result = calibrate(config, output, args.resume)
                elif args.action == "generate":
                    run_stage(config, output, "prepare", split="test")
                    ensure_generation_files(output)
                    for mode in ("clean", "watermarked") if args.mode == "both" else (args.mode,):
                        run_stage(config, output, "generate", mode, "test", resume=args.resume)
                    result = {"status": "complete", "output": str(output)}
                else:
                    from .runner import run
                    # build_config already rejects existing outputs without
                    # --resume and saves this run's authenticated configuration.
                    result = run(config, output, resume=True)
                    summary = json.loads((output / "summary.json").read_text())
                    name = config["datasets"][0]["name"]
                    try:
                        if summary["detection"]["datasets"][name]["status"] != "ok":
                            raise ValueError("Detection score coverage is incomplete")
                        for report in summary["quality"][name].values():
                            require_quality(name, report, config["datasets"][0]["limit"])
                    except ValueError as exc:
                        state = json.loads((output / "run_state.json").read_text())
                        state.update(status="failed", error=str(exc))
                        write_json(output / "run_state.json", state)
                        raise
            print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    except (ValueError, RuntimeError, OSError, ImportError, KeyError, TypeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
