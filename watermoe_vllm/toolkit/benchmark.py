"""Single-node GPU groups for Qwen3 text, math and code experiments.

One independent C4 calibration artifact per algorithm is frozen or verified
before evaluation. This launcher never tunes on the final tests.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

from ..io import read_jsonl, write_json, write_jsonl
from .config import DEFAULTS, deployment_assets, fingerprint, library_versions, merge, validate

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/benchmarks/qwen3_c4_gsm8k.json"
CODE_DATASETS = ("apps", "codecontests")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def device_groups(devices, size, allocation=None):
    values = [item.strip() for item in devices.split(",")]
    if not values or any(not v or any(c.isspace() for c in v) for v in values) or len(set(values)) != len(values):
        raise ValueError("GPU identifiers must be nonempty and unique")
    if allocation is not None and not set(values) <= set(allocation.split(",")):
        raise ValueError("Requested devices must belong to the scheduler's CUDA_VISIBLE_DEVICES allocation")
    if size < 1 or len(values) % size:
        raise ValueError("Visible GPU count must be divisible by --gpus-per-job/--tp")
    return [values[start:start + size] for start in range(0, len(values), size)]


def child_environment(group):
    env = os.environ.copy()
    # Each job forms a fresh local world; inherited torchrun ranks must not join
    # all eight GPUs into one process group. vLLM mp chooses a free rendezvous port.
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK",
                "ROLE_RANK", "MASTER_ADDR", "MASTER_PORT", "VLLM_PORT"):
        env.pop(key, None)
    env["CUDA_VISIBLE_DEVICES"] = ",".join(group)
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    env["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
    env.setdefault("NCCL_DEBUG", "WARN")
    return env


def dataset_sources(settings):
    from .datasets import DATASET_FILES
    overrides = settings.get("dataset_paths", {})
    root = Path(settings["dataset_root"])
    sources = {}
    for name in dict.fromkeys(["c4", *settings["datasets"]]):
        canonical = root / name / "test.jsonl"
        sources[name] = (Path(overrides[name]) if name in overrides else
                         canonical if canonical.is_file() else root / DATASET_FILES[name])
    return sources


def sample_splits(settings, output, tokenizer):
    from .datasets import load_dataset
    from .tokenization import tokenize_example
    paths = dataset_sources(settings)
    c4 = load_dataset("c4", path=paths["c4"])
    unique, seen, duplicates, too_long = [], set(), 0, 0
    for example in c4:
        ids = tokenize_example(example, tokenizer)
        identity = fingerprint(ids)
        if identity in seen:
            duplicates += 1
            continue
        seen.add(identity)
        if len(ids) + settings["budgets"]["c4"]["max_tokens"] + 1 > settings["engine"]["max_model_len"]:
            too_long += 1
            continue
        unique.append(example)
    count, calibration = settings["test_samples"], settings["calibration_samples"]
    if len(unique) < count + calibration:
        raise ValueError(f"Need {count + calibration} unique, eligible C4 prompts; found {len(unique)}")
    selected = random.Random(settings["seed"]).sample(unique, count + calibration)
    groups = {"calibration": selected[:calibration], "c4": selected[calibration:]}
    if "gsm8k" in settings["datasets"]:
        gsm = load_dataset("gsm8k", path=paths["gsm8k"])
        if len(gsm) < count:
            raise ValueError(f"GSM8K only has {len(gsm)} rows; requested {count}")
        groups["gsm8k"] = random.Random(settings["seed"]).sample(gsm, count)
        for example in groups["gsm8k"]:
            ids = tokenize_example(example, tokenizer)
            if len(ids) + settings["budgets"]["gsm8k"]["max_tokens"] + 1 > settings["engine"]["max_model_len"]:
                raise ValueError(f"GSM8K prompt {example.id} plus output cannot fit max_model_len")
    code_filtering = {}
    for dataset in (name for name in CODE_DATASETS if name in settings["datasets"]):
        from ..apps import apps_tests_error
        examples = load_dataset(dataset, path=paths[dataset])
        eligible, code_seen = [], set()
        filtering = {"source_rows": len(examples), "missing_tests": 0,
                     "duplicate_prompts": 0, "overlength_prompts": 0}
        if dataset == "codecontests":
            filtering["file_io_problems"] = 0
        code_filtering[dataset] = filtering
        for example in examples:
            if apps_tests_error(example.metadata.get("input_output")):
                filtering["missing_tests"] += 1
                continue
            if dataset == "codecontests" and (example.metadata.get("input_file") or example.metadata.get("output_file")):
                filtering["file_io_problems"] += 1
                continue
            ids = tokenize_example(example, tokenizer)
            key = fingerprint(ids)
            if key in code_seen:
                filtering["duplicate_prompts"] += 1
                continue
            code_seen.add(key)
            if len(ids) + settings["budgets"][dataset]["max_tokens"] + 1 > settings["engine"]["max_model_len"]:
                filtering["overlength_prompts"] += 1
                continue
            eligible.append(example)
        if len(eligible) < count:
            label = "APPS" if dataset == "apps" else "CodeContests"
            raise ValueError(f"{label} needs {count} unique problems with complete tests and prompts; found {len(eligible)}. Set dataset_paths.{dataset} to a tested export")
        groups[dataset] = random.Random(settings["seed"]).sample(eligible, count)
    # Check token context identity across calibration and both test datasets.
    calibration_hashes = {fingerprint(tokenize_example(ex, tokenizer)) for ex in groups["calibration"]}
    for name, examples in groups.items():
        if name == "calibration":
            continue
        hashes = [fingerprint(tokenize_example(ex, tokenizer)) for ex in examples]
        if len(set(hashes)) != len(hashes) or calibration_hashes & set(hashes):
            raise ValueError(f"Duplicate or calibration-overlapping prompts in {name}")
    manifest = {"seed": settings["seed"], "sources": {name: {"path": str(path), "sha256": file_hash(path)}
                for name, path in paths.items() if name == "c4" or name in settings["datasets"]},
                "c4_source_rows": len(c4), "c4_duplicate_prompts_removed": duplicates,
                "c4_overlength_prompts_removed": too_long, "splits": {}}
    for name, filtering in code_filtering.items():
        manifest[f"{name}_filtering"] = filtering
    output.mkdir(parents=True, exist_ok=True)
    for name, examples in groups.items():
        path = output / f"{name}.jsonl"
        records = [asdict(ex) for ex in examples]
        write_jsonl(path, records)
        manifest["splits"][name] = {"path": str(path), "count": len(examples),
                                    "ids": [ex.id for ex in examples], "sha256": file_hash(path)}
    write_json(output / "manifest.json", manifest)
    return manifest


def experiment_config(settings, output, algorithm, dataset, *, calibration=False):
    from .algorithms.registry import create_watermark
    engine = dict(settings["engine"], tensor_parallel_size=settings["gpus_per_job"],
                  pipeline_parallel_size=1, data_parallel_size=1,
                  distributed_executor_backend="mp",
                  max_num_seqs=settings["engine"].get("max_num_seqs", settings["batch_size"]))
    deployment = {"backend": "vllm", "model": settings["model"], "model_family": "qwen3_moe",
                  "batch_size": settings["batch_size"], "engine": engine}
    # Expand actual class defaults into saved configs (KGW gamma=.6, delta=2).
    parameters = create_watermark(algorithm, settings["algorithm_configs"][algorithm]).config
    config = merge(DEFAULTS, {
        "algorithm": {"name": algorithm, "config": parameters}, "seed": settings["seed"],
        "generation": dict(deployment, sampling={**settings["sampling"], **settings["budgets"]["c4"]}),
        "detection": deployment,
        "datasets": [{"name": dataset, "path": str(output / "data" / f"{dataset}.jsonl"),
                      "limit": settings["test_samples"], "sampling": settings["budgets"][dataset]}],
        "calibration": {"protocol": "fixed", "target_fpr": settings["target_fpr"],
            "artifact": None if calibration else settings.get("calibration_artifacts", {}).get(
                algorithm, str(output / "calibration" / algorithm / "calibration.json")),
            "datasets": [{"name": "c4", "path": str(output / "data/calibration.jsonl"),
                          "limit": settings["calibration_samples"], "sampling": settings["budgets"]["c4"]}] if calibration else []},
        "quality": {"enabled": True, "reference_logprobs": True, **settings.get("quality", {})},
        "hidden_states": {"enabled": False}})
    return validate(config)


def validate_frozen_calibrations(settings, output, tokenizer_fingerprint):
    """Reuse only the exact model/precision/algorithm/tokenizer calibration."""
    from .algorithms.registry import create_watermark
    from .calibration.base import CalibrationArtifact
    from .config import detector_identity
    checks = {}
    for name, path in settings.get("calibration_artifacts", {}).items():
        if name not in settings["algorithms"]:
            raise ValueError(f"Calibration artifact supplied for unrequested algorithm {name}")
        config = experiment_config(settings, output, name, settings["datasets"][0])
        artifact = CalibrationArtifact.load(path)
        identity = detector_identity(config, tokenizer_fingerprint)
        if (artifact.algorithm != name or artifact.algorithm_fingerprint != create_watermark(**config["algorithm"]).fingerprint
                or artifact.detector_fingerprint != identity["fingerprint"]
                or artifact.tokenizer_fingerprint != tokenizer_fingerprint):
            raise ValueError("Frozen calibration does not match algorithm/model/precision/TP/batch/tokenizer; recalibrate")
        if (artifact.protocol != "pooled" or artifact.calibration_datasets != ("c4",)
                or artifact.target_fpr != settings["target_fpr"]
                or artifact.calibration_count != settings["calibration_samples"] or artifact.threshold is None):
            raise ValueError("Frozen calibration must match the requested C4 count and target FPR")
        checks[name] = {"path": str(Path(path).resolve()), "sha256": file_hash(path),
            "artifact_id": artifact.artifact_id, "threshold": artifact.threshold,
            "calibration_count": artifact.calibration_count}
        if identity["runtime_limit_changes"]:
            checks[name]["detector_runtime_compatibility"] = identity
    return checks


def run_pool(jobs, groups, output):
    """Run bounded independent jobs; stop whole process groups on any failure."""
    pending, active, records = list(jobs), {}, []
    output.mkdir(parents=True, exist_ok=True)
    try:
        while pending or active:
            for slot, group in enumerate(groups):
                if slot in active or not pending:
                    continue
                job = pending.pop(0)
                log_path = output / f"{job['name']}.log"
                log = log_path.open("a")
                process = subprocess.Popen(job["command"], env=child_environment(group),
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                row = {"name": job["name"], "devices": group, "pid": process.pid,
                       "command": job["command"], "log": str(log_path), "status": "running"}
                records.append(row)
                active[slot] = (process, log, row)
                print(f"[{job['name']}] GPUs={','.join(group)} log={log_path}", flush=True)
            for slot, (process, log, row) in list(active.items()):
                result = process.poll()
                if result is None:
                    continue
                log.close()
                row.update(returncode=result, status="complete" if result == 0 else "failed")
                del active[slot]
                if result:
                    raise RuntimeError(f"Job {row['name']} failed ({result}); inspect {row['log']}")
            write_json(output / "jobs.json", records)
            if active:
                time.sleep(.5)
    finally:
        for process, log, row in active.values():
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for process, log, row in active.values():
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            # The driver may exit before a stuck NCCL worker. Kill remaining
            # members of this job's session even when its leader has exited.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            log.close()
            row.update(status="aborted", returncode=process.returncode)
        for job in pending:
            records.append({"name": job["name"], "status": "not_started"})
        write_json(output / "jobs.json", records)


def calibration_worker(config_path, output, resume):
    from .algorithms.registry import create_watermark
    from .calibration import get_calibrator
    from .config import load_config
    config = load_config(config_path)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "calibration.done.json"
    inputs = fingerprint({"config": config, "assets": deployment_assets(config["detection"]),
        "libraries": library_versions(), "data": {entry["path"]: file_hash(entry["path"])
        for entry in config["datasets"] + config["calibration"]["datasets"]}})
    previous = json.loads(marker.read_text()) if marker.exists() else {}
    if resume and previous.get("inputs") == inputs and all((output / name).is_file() and file_hash(output / name) == value
                                                           for name, value in previous.get("files", {}).items()):
        return
    if marker.exists() and not resume:
        raise ValueError("Calibration exists; use --resume or a new output directory")
    write_json(output / "resolved_config.json", config)
    algorithm = create_watermark(**config["algorithm"])
    phases = [("prepare", None, None), ("generate", "clean", "calibration")]
    phases += [("evidence", mode, "calibration") for mode in algorithm.detection_requirements.evidence_modes]
    phases += [("score", None, "calibration")]
    for action, mode, split in phases:
        command = [sys.executable, "-m", "watermoe_vllm.toolkit", "_phase", "--config", str(config_path),
                   "--output", str(output), "--action", action]
        if mode:
            command += ["--mode", mode]
        if split:
            command += ["--split", split]
        label = f"{action}.{mode or 'all'}"
        print(f"[{label}] calibration phase", flush=True)
        with (output / f"{label}.log").open("w") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    rows = read_jsonl(output / "scores.jsonl")
    if len(rows) != len(read_jsonl(config["calibration"]["datasets"][0]["path"])):
        raise RuntimeError("Incomplete calibration scores")
    if any(not row.get("available") or row.get("score") is None or not math.isfinite(row["score"]) for row in rows):
        raise RuntimeError("Calibration requires complete finite detector coverage")
    artifact = get_calibrator(algorithm.name).fit(rows, config["calibration"]["target_fpr"])
    if artifact.threshold is None:
        raise ValueError("Too few calibration samples for a finite threshold at the requested FPR")
    artifact.save(output / "calibration.json")
    files = [path for path in output.iterdir() if path.suffix in (".json", ".jsonl") and path != marker]
    write_json(marker, {"inputs": inputs, "calibration_only": True,
                        "files": {path.name: file_hash(path) for path in files}})


def summarize(settings, output):
    rows = []
    for algorithm in settings["algorithms"]:
        artifact_ids = set()
        for dataset in settings["datasets"]:
            path = output / "evaluation" / f"{algorithm}_{dataset}" / "summary.json"
            report = json.loads(path.read_text())
            detection = report["detection"]
            for mode in ("clean", "watermarked"):
                count = detection["overall"]["counts"][mode]
                if count["total"] != settings["test_samples"] or count["scored"] != settings["test_samples"]:
                    raise RuntimeError(f"{algorithm}/{dataset}: incomplete final test coverage")
            artifact_ids.add(detection["artifact_id"])
            if dataset in CODE_DATASETS:
                for mode in ("clean", "watermarked"):
                    quality = report["quality"][dataset][mode]
                    if (quality["availability"].get("code", {}).get("status") != "ok"
                            or any(quality["metric_counts"].get(metric, 0) != settings["test_samples"]
                                   for metric in ("code_pass_at_1", "code_test_case_pass_rate"))):
                        raise RuntimeError(f"{algorithm}/{dataset}/{mode}: incomplete code evaluation coverage")
            rows.append({"algorithm": algorithm, "dataset": dataset, "summary": str(path),
                "threshold": detection["threshold"], "artifact_id": detection["artifact_id"],
                "clean_count": settings["test_samples"], "watermarked_count": settings["test_samples"],
                **{key: detection["overall"][key] for key in ("fpr", "tpr", "auc")},
                "quality": {mode: report["quality"][dataset][mode]["aggregate"] for mode in ("clean", "watermarked")}})
        if len(artifact_ids) != 1:
            raise RuntimeError("All datasets must use the identical frozen calibration artifact")
    write_json(output / "results.json", {"status": "complete", "parameters": settings["algorithm_configs"],
        "test_pairs_per_algorithm_dataset": settings["test_samples"], "rows": rows})
    print(json.dumps({"status": "complete", "results": str(output / "results.json")}, ensure_ascii=False), flush=True)


def main(argv=None):
    if (argv or sys.argv[1:])[:1] == ["_calibrate"]:
        parser = argparse.ArgumentParser()
        parser.add_argument("command")
        parser.add_argument("--config", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--resume", action="store_true")
        args = parser.parse_args(argv)
        return calibration_worker(args.config, args.output, args.resume)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=os.environ.get("MODEL"))
    parser.add_argument("--dataset-root", default=os.environ.get("DATASET_ROOT"))
    parser.add_argument("--devices", help="Literal GPU IDs/UUIDs from the scheduler allocation")
    for name in ("batch-size", "test-samples", "calibration-samples", "seed"):
        parser.add_argument("--" + name, type=int)
    parser.add_argument("--gpus-per-job", "--tp", dest="gpus_per_job", type=int)
    parser.add_argument("--algorithms", choices=("kgw", "watermoe"), nargs="+")
    from .datasets import canonical_dataset_name
    parser.add_argument("--datasets", type=canonical_dataset_name, choices=("c4", "gsm8k", *CODE_DATASETS), nargs="+")
    parser.add_argument("--dataset-path", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--recalibrate", action="store_true", help="Generate a new C4 calibration instead of reusing artifacts")
    parser.add_argument("--c4-tokens", type=int)
    parser.add_argument("--gsm8k-max-tokens", type=int)
    parser.add_argument("--apps-max-tokens", type=int)
    parser.add_argument("--codecontests-max-tokens", "--codecontent-max-tokens", dest="codecontests_max_tokens", type=int)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-nccl-probe", action="store_true")
    args = parser.parse_args(argv)
    settings = json.loads(args.config.read_text())
    for key in ("model", "dataset_root", "batch_size", "test_samples", "calibration_samples", "seed", "gpus_per_job", "algorithms", "datasets"):
        if getattr(args, key) is not None:
            settings[key] = getattr(args, key)
    settings["datasets"] = [canonical_dataset_name(name) for name in settings["datasets"]]
    if args.recalibrate:
        settings["calibration_artifacts"] = {}
    for item in args.dataset_path:
        name, separator, path = item.partition("=")
        if not separator or not path:
            raise ValueError("--dataset-path must be NAME=PATH")
        settings.setdefault("dataset_paths", {})[canonical_dataset_name(name)] = path
    for field in ("dataset_paths", "calibration_artifacts"):
        if field in settings:
            settings[field] = {key: str((ROOT / Path(value).expanduser()).resolve()) for key, value in settings[field].items()}
    if args.c4_tokens is not None:
        settings["budgets"]["c4"].update(min_tokens=args.c4_tokens, max_tokens=args.c4_tokens)
    if args.gsm8k_max_tokens is not None:
        settings["budgets"]["gsm8k"]["max_tokens"] = args.gsm8k_max_tokens
    if args.apps_max_tokens is not None:
        settings["budgets"]["apps"]["max_tokens"] = args.apps_max_tokens
    if args.codecontests_max_tokens is not None:
        settings["budgets"]["codecontests"]["max_tokens"] = args.codecontests_max_tokens
    for key in ("batch_size", "test_samples", "calibration_samples", "gpus_per_job"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not settings["algorithms"] or not set(settings["algorithms"]) <= {"kgw", "watermoe"}:
        raise ValueError("algorithms must contain kgw and/or watermoe")
    if not settings["datasets"] or not set(settings["datasets"]) <= {"c4", "gsm8k", *CODE_DATASETS}:
        raise ValueError("datasets must contain c4, gsm8k, apps and/or codecontests")
    if not 0 < settings["target_fpr"] < 1 or settings["calibration_samples"] < math.ceil(1 / settings["target_fpr"]) - 1:
        raise ValueError("Calibration sample count cannot produce a finite threshold at target_fpr")
    if len(set(settings["algorithms"])) != len(settings["algorithms"]) or len(set(settings["datasets"])) != len(settings["datasets"]):
        raise ValueError("Repeated algorithms/datasets would duplicate experiments")
    settings["model"] = str(Path(settings["model"]).expanduser().resolve())
    settings["dataset_root"] = str(Path(settings["dataset_root"]).expanduser().resolve())
    model_config = json.loads((Path(settings["model"]) / "config.json").read_text())
    weight_index = Path(settings["model"]) / "model.safetensors.index.json"
    if weight_index.exists():
        shards = set(json.loads(weight_index.read_text())["weight_map"].values())
        if any(not (Path(settings["model"]) / shard).is_file() for shard in shards):
            raise FileNotFoundError("The model checkpoint has missing weight shards")
    tp = settings["gpus_per_job"]
    if model_config.get("model_type") != "qwen3_moe" or model_config.get("num_experts") != 128:
        raise ValueError("This launcher targets the verified Qwen3-MoE 128-expert adapter")
    if model_config["num_attention_heads"] % tp or 128 % tp:
        raise ValueError("TP must divide the model attention heads and expert count")
    allocation = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = args.devices or allocation or "0,1,2,3,4,5,6,7"
    groups = device_groups(devices, tp, allocation)
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    from .tokenization import load_tokenizer, tokenizer_identity
    tokenizer = load_tokenizer({"model": settings["model"]})
    sources = dataset_sources(settings)
    identity = {"settings": settings, "source_hashes": {key: file_hash(path) for key, path in sources.items()},
                "tokenizer": tokenizer_identity(tokenizer), "devices": devices}
    frozen = validate_frozen_calibrations(settings, output, identity["tokenizer"])
    if frozen:
        identity["calibration_hashes"] = {name: item["sha256"] for name, item in frozen.items()}
    previous = output / "experiment.json"
    if previous.exists() and json.loads(previous.read_text()) != identity:
        raise ValueError("Output configuration/data/allocation changed; use a new directory")
    write_json(previous, identity)
    sample_splits(settings, output / "data", tokenizer)
    jobs, calibration_jobs = [], []
    for algorithm in settings["algorithms"]:
        config_path = output / "configs" / f"calibration_{algorithm}.json"
        write_json(config_path, experiment_config(settings, output, algorithm, "c4", calibration=True))
        command = [sys.executable, "-m", __name__ if __name__ != "__main__" else "watermoe_vllm.toolkit.benchmark",
                   "_calibrate", "--config", str(config_path), "--output", str(output / "calibration" / algorithm)]
        if args.resume:
            command.append("--resume")
        if algorithm not in frozen:
            calibration_jobs.append({"name": f"calibration_{algorithm}", "command": command})
        for dataset in settings["datasets"]:
            config_path = output / "configs" / f"{algorithm}_{dataset}.json"
            config = experiment_config(settings, output, algorithm, dataset)
            from .runner import plan
            result = plan(config)
            if result["issues"]:
                raise ValueError("; ".join(result["issues"]))
            write_json(config_path, config)
            command = [sys.executable, "-m", "watermoe_vllm.toolkit", "run", "--config", str(config_path),
                       "--output", str(output / "evaluation" / f"{algorithm}_{dataset}")]
            if args.resume:
                command.append("--resume")
            jobs.append({"name": f"{algorithm}_{dataset}", "command": command})
    planned = {"gpu_groups": groups, "gpus_per_job": tp, "request_batch_size": settings["batch_size"],
        "simultaneous_gpu_jobs": min(len(groups), len(jobs)), "calibration_jobs": calibration_jobs,
        "evaluation_jobs": jobs, "parameter_search": False,
        "protocol": "Independent C4 clean calibration, one frozen threshold per algorithm across requested datasets; final clean/watermarked each use test_samples prompts"}
    if frozen:
        planned["reused_calibrations"] = frozen
    if set(CODE_DATASETS) & set(settings["datasets"]):
        from .quality import preflight_code_quality
        planned["code_quality_preflight"] = preflight_code_quality(settings.get("quality", {}))
    write_json(output / "plan.json", planned)
    print(json.dumps(planned, indent=2, ensure_ascii=False), flush=True)
    if args.plan_only:
        return
    # A valid EngineArgs signature does not imply valid plugin identifiers.
    # Load token processors before NCCL checks, calibration, or model startup.
    from .algorithms.registry import create_watermark
    from .backends.vllm import engine_options, validate_custom_logits_processors
    checks = {}
    for algorithm in settings["algorithms"]:
        config = experiment_config(settings, output, algorithm, "c4")
        options = engine_options(config["generation"], create_watermark(**config["algorithm"]), watermark=True)
        checks[algorithm] = validate_custom_logits_processors(options)
    write_json(output / "native-logits-preflight.json", checks)
    import torch
    from importlib.metadata import entry_points
    if not torch.cuda.is_available() or torch.cuda.device_count() < len(devices.split(",")):
        raise RuntimeError("Requested GPU allocation is not visible to PyTorch; run inside the GPU job")
    if "watermoe" in settings["algorithms"] and not any(ep.name == "watermoe" for ep in entry_points(group="vllm.general_plugins")):
        raise RuntimeError("Register the package with: python -m pip install -e . --no-deps --no-build-isolation")
    try:
        topology = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True, check=False)
        (output / "gpu-topology.txt").write_text(topology.stdout + topology.stderr)
    except FileNotFoundError:
        (output / "gpu-topology.txt").write_text("nvidia-smi executable unavailable; NCCL probe is still required\n")
    if not args.skip_nccl_probe:
        probes = [{"name": f"group_{index}", "command": [sys.executable, "-m", "watermoe_vllm.toolkit.nccl_probe"]}
                  for index in range(min(len(groups), len(jobs)))]
        run_pool(probes, groups, output / "logs/nccl")
    run_pool(calibration_jobs, groups, output / "logs/calibration")
    run_pool(jobs, groups, output / "logs/evaluation")
    summarize(settings, output)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
