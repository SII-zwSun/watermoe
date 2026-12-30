"""Validated, serializable experiment settings. No GPU imports."""
from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKER_EXTENSION = "watermoe_vllm.worker_extension.WaterMoEWorkerExtension"
COMPILE_CACHE_NAMESPACE = "watermoe_vllm"
# Bump when routing or graph construction changes incompatibly with cached code.
ADAPTER_CACHE_VERSION = "qwen3-deepseek-phi-qwen2-keyed-router-v4"
DEFAULTS = {
    "model_family": "qwen3_moe",
    "trust_remote_code": False,
    "model": "/path/to/model",
    "dataset_root": str(ROOT / "data"),
    "dataset_files": {},
    "datasets": ["c4", "booksum", "eli5", "multinews", "gsm8k", "fiqa", "ifeval"],
    "limit": 100, "offset": 0, "seed": 42,
    "watermark": {"bias": 0.8, "hash_key": 15485863, "green_fraction": 0.5,
                  "map_mode": "keyed", "first_layer": "skip"},
    "engine": {"tensor_parallel_size": 1, "pipeline_parallel_size": 1,
               "dtype": "bfloat16", "max_model_len": 32768,
               "max_num_seqs": 16, "max_num_batched_tokens": 8192,
               "gpu_memory_utilization": 0.9, "enforce_eager": True,
               "enable_prefix_caching": False, "enable_chunked_prefill": True,
               "kv_cache_dtype": "auto", "moe_backend": "triton"},
    "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20,
                 "max_tokens": 8192, "repetition_penalty": 1.0},
    "continuation_max_tokens": 400,
    "max_tokens_by_dataset": {},
    "prompting": {"truncate_datasets": [], "thinking_expected": None, "chat_template": True},
    "detection": {"score": "llr_mean",
                  "threshold": 0.0, "calibration_pairs": 0,
                  "target_fprs": [0.01, 0.05], "scope": "all", "engine_overrides": {}},
    "quality": {"bertscore_model": None,
                "ifeval_module": "instruction_following_eval.evaluation_lib"},
    "warmup": True,
    "benchmark": {"require_generation_tokens": None, "prefix_cache_prewarm": False,
                  "collect_engine_metrics": False},
}


def merge(base, overrides):
    out = copy.deepcopy(base)
    for key, value in overrides.items():
        out[key] = merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else copy.deepcopy(value)
    return out


def load_config(path=None):
    return validate(merge(DEFAULTS, json.loads(Path(path).read_text()) if path else {}))


def validate(config):
    unknown = set(config) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    from .profiles import ARCHITECTURES
    if config["model_family"] not in ARCHITECTURES:
        raise ValueError(f"model_family must be one of {list(ARCHITECTURES)}")
    if not isinstance(config["prompting"]["chat_template"], bool):
        raise ValueError("prompting.chat_template must be boolean")
    if not isinstance(config["trust_remote_code"], bool):
        raise ValueError("trust_remote_code must be boolean")
    if any(not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in config["max_tokens_by_dataset"].values()):
        raise ValueError("max_tokens_by_dataset budgets must be positive integers")
    if config["prompting"]["thinking_expected"] not in (None, True, False):
        raise ValueError("prompting.thinking_expected must be null or boolean")
    engine = config["engine"]
    if config["model_family"] in ("phimoe", "qwen2_moe"):
        if engine.get("enable_expert_parallel") or engine.get("enable_eplb"):
            raise ValueError("Phi/Qwen1.5 adapters support tensor parallelism, not EP/EPLB")
    if engine.get("pipeline_parallel_size", 1) != 1:
        raise ValueError("Pipeline parallelism needs cross-stage expert-chain transport; use pipeline_parallel_size=1")
    if engine.get("data_parallel_size", 1) != 1:
        raise ValueError("This offline runner uses one DP replica; run separate output directories for independent replicas")
    if engine.get("enable_eplb") and not engine.get("enable_expert_parallel"):
        raise ValueError("EPLB requires enable_expert_parallel=true")
    if engine.get("enable_dbo") or engine.get("ubatch_size", 1) > 1:
        raise ValueError("DBO microbatch interleaving is not validated for the cross-layer expert chain")
    if any(engine.get(key, 1) != 1 for key in ("prefill_context_parallel_size", "decode_context_parallel_size")):
        raise ValueError("Context parallelism needs a separately validated expert-row transport adapter")
    if engine.get("quantization"):
        raise ValueError("Use the provided BF16 checkpoint. Quantized router paths require a separate verified adapter")
    if engine.get("cpu_offload_gb", 0) > 0 or engine.get("offload_group_size", 0) > 0:
        raise ValueError("Weight offload requires moving the green maps with the gates; this adapter requires GPU-resident weights")
    # Engine overrides must never change the target model, architecture, or raw
    # probabilities used by the likelihood test.
    forbidden = {"model", "seed", "tokenizer", "tokenizer_mode", "hf_overrides", "trust_remote_code", "logprobs_mode", "load_format"} & set(engine)
    if forbidden:
        raise ValueError(f"Reserved engine options: {sorted(forbidden)}")
    spec = engine.get("speculative_config")
    if spec:
        if spec.get("method") not in ("ngram", "ngram_gpu", "draft_model"):
            raise ValueError("Use ngram/ngram_gpu or an explicit draft_model; EAGLE/MTP need compatible draft weights")
        if spec.get("method") == "draft_model" and not spec.get("model"):
            raise ValueError("draft_model requires a local draft model path")
        if spec.get("rejection_sample_method", "strict") != "strict":
            raise ValueError("Use strict speculative rejection sampling to preserve the target distribution")
    if config["limit"] is not None and config["limit"] <= 0:
        raise ValueError("limit must be positive or null for the complete local export")
    if config["offset"] < 0 or not config["datasets"]:
        raise ValueError("offset must be nonnegative and datasets must not be empty")
    if config["sampling"]["max_tokens"] < 1 or config["continuation_max_tokens"] < 1:
        raise ValueError("generation token budgets must be positive")
    watermark = config["watermark"]
    if watermark["green_fraction"] != 0.5 or watermark["map_mode"] != "keyed":
        raise ValueError("This experiment requires a keyed map with exactly half the routed experts green")
    det = config["detection"]
    if det["score"] != "llr_mean":
        raise ValueError("WaterMoE only supports detection.score='llr_mean'; recalibrate old thresholds")
    if "delta_threshold" in det:
        raise ValueError("Remove detection.delta_threshold: llr_mean averages all signed token LLRs")
    if det["scope"] not in ("all", "final") or det["calibration_pairs"] < 0:
        raise ValueError("Invalid detection scope or calibration count")
    if det.get("engine_overrides"):
        scoring_config = copy.deepcopy(config)
        scoring_config["engine"] = merge(engine, det["engine_overrides"])
        scoring_config["detection"]["engine_overrides"] = {}
        validate(scoring_config)
    return config


def engine_kwargs(config, mode, *, scoring=False):
    from .profiles import ARCHITECTURES
    engine = copy.deepcopy(config["engine"])
    if scoring:
        engine = merge(engine, config["detection"].get("engine_overrides", {}))
        # Prompt likelihoods have no sampling/rejection correction. Speculation
        # is relevant to generation, and is disabled in the scoring process.
        engine.pop("speculative_config", None)
        engine["enable_prefix_caching"] = False
        engine["kv_sharing_fast_prefill"] = False
    configured_extension = engine.get("worker_extension_cls")
    if configured_extension and configured_extension != WORKER_EXTENSION:
        raise ValueError("WaterMoE uses its own named worker RPC extension; remove the conflicting worker_extension_cls")
    # vLLM 0.19.1's default msgpack IPC rejects function objects. Register
    # methods at worker initialization and send method names, never callbacks.
    engine["worker_extension_cls"] = WORKER_EXTENSION
    # transformers 5.6 configs are dataclasses: vLLM's native hash omits our
    # dynamically attached hf_config.watermoe, and also ignores hf_overrides.
    # Without an explicit native cache factor, watermark generation can load a
    # previously compiled clean graph. Include all algorithm settings so keys
    # and bias changes cannot silently reuse a graph with old constants either.
    cache_identity = {
        "adapter_version": ADAPTER_CACHE_VERSION,
        "mode": mode,
        "watermark": copy.deepcopy(config["watermark"]),
    }
    if config["model_family"] != "qwen3_moe":
        cache_identity["model_family"] = config["model_family"]
    if config["model_family"] == "deepseek_moe":
        from .deepseek_tokenizer import MODE, PROTOCOL
        engine["tokenizer_mode"] = MODE
        cache_identity["tokenizer_protocol"] = PROTOCOL
    elif config["model_family"] == "phimoe":
        from .phimoe_tokenizer import MODE, PROTOCOL
        engine["tokenizer_mode"] = MODE
        cache_identity["tokenizer_protocol"] = PROTOCOL
    additional = engine.get("additional_config", {})
    if not isinstance(additional, dict):
        raise ValueError("WaterMoE requires engine.additional_config to be a JSON object")
    if COMPILE_CACHE_NAMESPACE in additional and additional[COMPILE_CACHE_NAMESPACE] != cache_identity:
        raise ValueError("engine.additional_config.watermoe_vllm is reserved for the WaterMoE compilation cache identity")
    additional[COMPILE_CACHE_NAMESPACE] = cache_identity
    engine["additional_config"] = additional
    return dict(
        model=config["model"], seed=config["seed"],
        trust_remote_code=config["trust_remote_code"],
        hf_overrides={"architectures": [ARCHITECTURES[config["model_family"]]],
                      "watermoe": dict(config["watermark"], enabled=mode == "watermarked")},
        logprobs_mode="raw_logprobs", **engine,
    )
