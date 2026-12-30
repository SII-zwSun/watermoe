"""Independent generation/detection deployments and reproducible experiment plans."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, separators=(",", ":")).encode()).hexdigest()


DEFAULTS = {
    "spec_water_algor": None,
    "algorithm": {"name": "kgw", "config": {}},
    "seed": 42,
    "generation": {
        "backend": "vllm", "model": "", "tokenizer": None, "batch_size": None,
        "model_family": "auto", "trust_remote_code": False,
        "engine": {"dtype": "bfloat16", "max_model_len": 4096,
                   "enforce_eager": True, "enable_prefix_caching": False},
        "placement": "target", "draft": None,
        "speculative": {"enabled": False, "num_tokens": 5, "method": "standard"},
        "sampling": {"min_tokens": 16, "max_tokens": 256, "temperature": 1.0,
                     "top_p": 1.0, "top_k": 0, "ignore_eos": False},
    },
    "detection": {"backend": "vllm", "model": "", "tokenizer": None, "batch_size": None,
                  "model_family": "auto", "trust_remote_code": False,
                  "sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "ignore_eos": False},
                  "engine": {"dtype": "bfloat16", "max_model_len": 4096,
                             "enforce_eager": True, "enable_prefix_caching": False}},
    "datasets": [],
    "calibration": {"protocol": "fixed", "target_fpr": 0.01,
                    "artifact": None, "datasets": [], "pairs_per_dataset": 100},
    "quality": {"enabled": True, "allow_code_execution": False,
                "reference_logprobs": False, "reference_deployment": None,
                "reference_prompt_format": "dataset", "thinking_expected": None},
    "hidden_states": {"enabled": False, "source_mode": "clean", "limit": 8, "trajectory": True},
}


def merge(base, overrides):
    out = copy.deepcopy(base)
    for key, value in overrides.items():
        out[key] = merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else copy.deepcopy(value)
    return out


def load_config(path=None, overrides=()):
    supplied = json.loads(Path(path).read_text()) if path else {}
    config = merge(DEFAULTS, supplied)
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError("--set must be PATH=JSON")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"--set value must be JSON: {item}") from exc
        parts, target = key.split("."), config
        for part in parts[:-1]:
            if part not in target or not isinstance(target[part], dict):
                raise ValueError(f"Unknown configuration path: {key}")
            target = target[part]
        if parts[-1] not in target and target is not config["algorithm"]["config"] and "engine" not in parts:
            raise ValueError(f"Unknown configuration path: {key}")
        target[parts[-1]] = value
    return validate(config)


def validate(config):
    from .algorithms.registry import canonical_name
    unknown = set(config) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown toolkit keys: {sorted(unknown)}")
    config = copy.deepcopy(config)
    from ..spec_water import resolve
    if config.get("spec_water_algor") is not None:
        resolve(config["spec_water_algor"])
        config["algorithm"]["name"] = "spec_water"
        config["algorithm"]["config"]["algorithm"] = config["spec_water_algor"]
    config["algorithm"]["name"] = canonical_name(config["algorithm"]["name"])
    if not isinstance(config["algorithm"]["config"], dict):
        raise ValueError("algorithm.config must be an object")
    if not isinstance(config["seed"], int) or isinstance(config["seed"], bool):
        raise ValueError("seed must be an integer")
    for phase in ("generation", "detection"):
        deployment = config[phase]
        batch = deployment.get("batch_size")
        if batch is not None and (isinstance(batch, bool) or not isinstance(batch, int) or batch < 1):
            raise ValueError(f"{phase}.batch_size must be a positive integer or null")
        if deployment["backend"] not in ("vllm", "hf"):
            raise ValueError(f"{phase}.backend must be vllm or hf")
        if not isinstance(deployment["model"], str) or not deployment["model"]:
            raise ValueError(f"{phase}.model is required")
        if not isinstance(deployment["engine"], dict):
            raise ValueError(f"{phase}.engine must be an object")
        if deployment["engine"].get("dtype", "auto") not in ("auto", "float32", "float16", "bfloat16", "fp32", "fp16", "bf16"):
            raise ValueError(f"Unsupported {phase} dtype")
        if set(deployment["engine"]) & {"model", "tokenizer", "hf_overrides", "logits_processors", "worker_extension_cls", "seed", "trust_remote_code"}:
            raise ValueError(f"Reserved {phase} engine option")
    gen = config["generation"]
    if gen["placement"] not in ("target", "draft", "both"):
        raise ValueError("placement must be target, draft or both")
    sample = gen["sampling"]
    for key in ("min_tokens", "max_tokens"):
        if not isinstance(sample[key], int) or isinstance(sample[key], bool):
            raise ValueError("Token budgets must be integers")
    if not 0 <= sample["min_tokens"] <= sample["max_tokens"] or sample["max_tokens"] < 1:
        raise ValueError("Require 0 <= min_tokens <= max_tokens and max_tokens > 0")
    _validate_sampling(sample)
    _validate_sampling({"min_tokens": 0, "max_tokens": 256, **config["detection"]["sampling"]})
    spec = gen["speculative"]
    if spec["method"] not in ("standard", "tradeoff", "ngram", "ngram_gpu", "draft_model"):
        raise ValueError("Unsupported speculative method")
    if spec["enabled"]:
        if not isinstance(spec["num_tokens"], int) or spec["num_tokens"] < 1:
            raise ValueError("speculative.num_tokens must be positive")
        if spec["method"] not in ("ngram", "ngram_gpu") and not (gen["draft"] or {}).get("model"):
            raise ValueError("Speculative decoding requires generation.draft.model")
    elif gen["placement"] != "target":
        raise ValueError("draft/both watermark placement requires speculative decoding")
    if not config["datasets"]:
        raise ValueError("At least one dataset is required")
    for entry in config["datasets"] + config["calibration"]["datasets"]:
        if not isinstance(entry, (str, dict)) or isinstance(entry, dict) and "name" not in entry:
            raise ValueError("Datasets must be names or objects with name/path/limit/offset")
        if isinstance(entry, dict) and "sampling" in entry:
            # A shared budget across methods is resolved per dataset, never per mode.
            per = merge(sample, entry["sampling"])
            _validate_sampling(per)
    cal = config["calibration"]
    if cal["protocol"] not in ("fixed", "per_dataset", "dynamic") or not 0 < cal["target_fpr"] < 1:
        raise ValueError("calibration protocol must be fixed/per_dataset/dynamic and 0 < target_fpr < 1")
    if cal["protocol"] == "fixed" and not cal["artifact"] and not cal["datasets"]:
        raise ValueError("Fixed calibration requires calibration.datasets or an existing artifact")
    if cal["protocol"] == "per_dataset" and cal["pairs_per_dataset"] < 1:
        raise ValueError("pairs_per_dataset must be positive")
    if cal["protocol"] == "per_dataset" and (cal["artifact"] or cal["datasets"]):
        raise ValueError("per_dataset uses held-out prompt pairs from datasets; remove artifact/datasets")
    if cal["protocol"] == "dynamic" and (cal["artifact"] or cal["datasets"]):
        raise ValueError("dynamic uses the evaluation ROC; remove calibration artifact/datasets")
    return config


def _validate_sampling(sample):
    for key in ("min_tokens", "max_tokens", "top_k"):
        if isinstance(sample[key], bool) or not isinstance(sample[key], int):
            raise ValueError(f"sampling.{key} must be an integer")
    if not 0 <= sample["min_tokens"] <= sample["max_tokens"] or sample["max_tokens"] < 1:
        raise ValueError("Invalid sampling token budget")
    if (isinstance(sample["temperature"], bool) or not math.isfinite(sample["temperature"])
            or sample["temperature"] <= 0 or isinstance(sample["top_p"], bool)
            or not math.isfinite(sample["top_p"]) or not 0 < sample["top_p"] <= 1 or sample["top_k"] < 0):
        raise ValueError("Sampling requires finite temperature > 0, 0 < top_p <= 1, integer top_k >= 0")
    if not isinstance(sample.get("ignore_eos", False), bool):
        raise ValueError("ignore_eos must be boolean")


def _detector_payload(config, tokenizer_fingerprint):
    from .algorithms.registry import create_watermark
    algorithm = create_watermark(**{"name": config["algorithm"]["name"], "config": config["algorithm"]["config"]})
    deployment = {"configuration": config["detection"], "assets": deployment_assets(config["detection"])} if algorithm.requires_model_for_detection else {"backend": "model_free"}
    return {"deployment": deployment, "tokenizer": tokenizer_fingerprint,
            "algorithm": algorithm.fingerprint, "algorithm_assets": algorithm_assets(algorithm.config),
            "libraries": library_versions()}


def detector_identity(config, tokenizer_fingerprint):
    """Reuse a frozen detector when only vLLM context/scheduler limits change.

    Legacy artifacts hash the entire deployment. Authenticate their adjacent
    resolved_config against that original hash before comparing configurations.
    Thresholds and artifacts remain immutable; actual runtime differences are
    returned for provenance. Model, precision, TP, batch, assets and libraries
    must still match. Different sequence lengths do not imply identical FPR.
    """
    payload = _detector_payload(config, tokenizer_fingerprint)
    actual = fingerprint(payload)
    result = {"fingerprint": actual, "execution_fingerprint": actual, "runtime_limit_changes": {}}
    path = config.get("calibration", {}).get("artifact")
    if config["detection"]["backend"] != "vllm" or not path or not Path(path).is_file():
        return result
    source_path = Path(path).parent / "resolved_config.json"
    if not source_path.is_file():
        return result
    from .calibration.base import CalibrationArtifact
    artifact = CalibrationArtifact.load(path)
    if artifact.detector_fingerprint == actual:
        return result
    source = json.loads(source_path.read_text())
    original = _detector_payload(source, tokenizer_fingerprint)
    if fingerprint(original) != artifact.detector_fingerprint:
        return result
    current_semantics, original_semantics = copy.deepcopy(payload), copy.deepcopy(original)
    changes = {}
    # These limits do not change the scoring model or truncate its input.
    # prepare/evidence still verify that each complete prompt + output fits.
    for key in ("max_model_len", "max_num_seqs"):
        current_engine = current_semantics["deployment"].get("configuration", {}).get("engine", {})
        original_engine = original_semantics["deployment"].get("configuration", {}).get("engine", {})
        current_value, original_value = current_engine.pop(key, None), original_engine.pop(key, None)
        if current_value != original_value:
            changes[key] = {"calibration": original_value, "evaluation": current_value}
    if changes and current_semantics == original_semantics:
        result.update(fingerprint=artifact.detector_fingerprint, runtime_limit_changes=changes,
                      source_config=str(source_path.resolve()), source_config_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest())
    return result


def detector_fingerprint(config, tokenizer_fingerprint):
    # Model-free methods deliberately share a detector across precision settings.
    return detector_identity(config, tokenizer_fingerprint)["fingerprint"]


def library_versions():
    from importlib.metadata import PackageNotFoundError, version
    result = {}
    for name in ("torch", "transformers", "vllm", "numpy", "sentence-transformers", "scipy"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def path_assets(value):
    """Small-file hashes and large-weight size/mtime manifests; no weight copies."""
    import hashlib
    path = Path(value).expanduser()
    if not path.exists():
        return {"path": str(path), "exists": False}
    candidates = [path] if path.is_file() else sorted(item for item in path.rglob("*") if item.is_file() and item.suffix in (".json", ".txt", ".model", ".safetensors", ".bin", ".pt"))
    result = {}
    for item in candidates:
        stat = item.stat()
        record = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        if stat.st_size <= 1024 * 1024:
            record["sha256"] = hashlib.sha256(item.read_bytes()).hexdigest()
        result[str(item.relative_to(path)) if path.is_dir() else item.name] = record
    return {"path": str(path.resolve()), "files": result,
            "large_file_identity": "size and mtime, not a full cryptographic hash of model weights"}


def deployment_assets(deployment):
    return {key: path_assets(deployment[key]) for key in ("model", "tokenizer") if deployment.get(key)}


def algorithm_assets(config):
    return {key: path_assets(config[key]) for key in ("embedder", "path_to_embedder", "embedding_path") if config.get(key)}


def expand_matrix(config, matrix):
    """Cartesian generation × detection deployments, preserving both directions."""
    plans = []
    for algorithm in matrix.get("algorithms", [config["algorithm"]]):
        algorithm = {"name": algorithm, "config": {}} if isinstance(algorithm, str) else {"config": {}, **algorithm}
        for gen in matrix.get("generation", [{"name": "base", "overrides": {}}]):
            for det in matrix.get("detection", [{"name": "base", "overrides": {}}]):
                name = f"{algorithm['name']}__{gen['name']}__{det['name']}"
                if Path(name).name != name or name in (".", ".."):
                    raise ValueError("Matrix names must be safe directory names")
                current = merge(config, {"algorithm": algorithm, "generation": gen.get("overrides", {}),
                                         "detection": det.get("overrides", {})})
                current["algorithm"] = copy.deepcopy(algorithm)
                plans.append({"name": name, "config": validate(current)})
    if len({plan["name"] for plan in plans}) != len(plans):
        raise ValueError("Duplicate matrix experiment names")
    return plans
