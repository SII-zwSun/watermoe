"""Best-effort evidence that requested deployment optimizations were exercised.

This module imports neither vLLM nor torch.  Prometheus counters are sampled and
subtracted around the measured workload, so engine warmup and cache priming do
not enter its acceptance/cache statistics.  Worker inspection runs outside the
model forward path; the optional EPLB wrapper counts calls without changing the
policy, routing, tensors, or returned values.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any


def _unavailable(reason):
    return {"available": False, "reason": reason}


def _finite_number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value if math.isfinite(value) else None
    return None


def _metric_record(metric):
    def get(name, default=None):
        return metric.get(name, default) if isinstance(metric, dict) else getattr(metric, name, default)

    record = {"name": str(get("name")), "labels": dict(get("labels", {})),
              "type": str(get("type", type(metric).__name__)).lower()}
    values = get("values")
    buckets = get("buckets")
    if values is not None:
        record.update(type="vector", values=[_finite_number(value) for value in values])
    elif buckets is not None:
        record.update(type="histogram", count=_finite_number(get("count")),
                      sum=_finite_number(get("sum")),
                      buckets={str(key): _finite_number(value) for key, value in buckets.items()})
    else:
        record["value"] = _finite_number(get("value"))
    return record


def capture_metrics(llm) -> dict:
    """Read ``LLM.get_metrics``; missing/disabled APIs remain explicit.

    vLLM's offline LLM defaults to disable_log_stats=True.  Experiments that
    request this evidence must explicitly construct it with that option False.
    """
    getter = getattr(llm, "get_metrics", None)
    if not callable(getter):
        return _unavailable("LLM.get_metrics is unavailable")
    try:
        return {"available": True, "metrics": [_metric_record(metric) for metric in getter()]}
    except Exception as exc:
        return _unavailable(f"{type(exc).__name__}: {exc}")


def _metric_key(record):
    return record["name"], tuple(sorted(record.get("labels", {}).items()))


def _subtract(current, previous):
    if current is None or previous is None:
        return None
    difference = current - previous
    # A reset counter cannot be represented as a workload delta.
    return difference if difference >= 0 else None


def metric_delta(before, after) -> dict:
    """Subtract monotonically increasing metrics, preserving every label set.

    Gauges are returned with their final value and ``aggregation='final'``;
    they cannot be interpreted as workload counters.  A counter first created
    during generation has a zero starting value.  Resets are represented by
    null, never by a negative hit count or a fabricated acceptance rate.
    """
    if not before.get("available") or not after.get("available"):
        return _unavailable("Metrics unavailable before or after measured generation")
    baseline = {_metric_key(record): record for record in before.get("metrics", [])}
    records = []
    for current in after.get("metrics", []):
        previous = baseline.get(_metric_key(current), {})
        record = {key: current[key] for key in ("name", "labels", "type")}
        if current["type"] == "gauge":
            record.update(value=current.get("value"), aggregation="final")
        elif "values" in current:
            prior = previous.get("values", [])
            record["values"] = [_subtract(value, prior[i] if i < len(prior) else 0)
                                for i, value in enumerate(current["values"])]
        elif "buckets" in current:
            record.update(count=_subtract(current.get("count"), previous.get("count", 0)),
                          sum=_subtract(current.get("sum"), previous.get("sum", 0)),
                          buckets={key: _subtract(value, previous.get("buckets", {}).get(key, 0))
                                   for key, value in current["buckets"].items()})
        else:
            record["value"] = _subtract(current.get("value"), previous.get("value", 0))
        records.append(record)

    def counter(name):
        selected = [record.get("value") for record in records
                    if record["name"] == name and record["type"] != "gauge"]
        return sum(selected) if selected and all(value is not None for value in selected) else None

    def ratio(numerator, denominator):
        return numerator / denominator if numerator is not None and denominator is not None and denominator > 0 else None

    hits = counter("vllm:prefix_cache_hits")
    queries = counter("vllm:prefix_cache_queries")
    drafts = counter("vllm:spec_decode_num_drafts")
    proposed = counter("vllm:spec_decode_num_draft_tokens")
    accepted = counter("vllm:spec_decode_num_accepted_tokens")
    accepted_per_position = [record["values"] for record in records
                             if record["name"] == "vllm:spec_decode_num_accepted_tokens_per_pos" and "values" in record]
    positions = None
    if accepted_per_position:
        length = max(map(len, accepted_per_position))
        positions = []
        for index in range(length):
            values = [row[index] for row in accepted_per_position if index < len(row)]
            positions.append(sum(values) if all(value is not None for value in values) else None)
    accepted_per_draft = ratio(accepted, drafts)
    return {"available": True, "metrics": records, "derived": {
        "prefix_cache_hits": hits, "prefix_cache_queries": queries,
        "prefix_cache_hit_rate": ratio(hits, queries),
        "spec_num_drafts": drafts, "spec_draft_tokens": proposed,
        "spec_accepted_tokens": accepted, "spec_acceptance_rate": ratio(accepted, proposed),
        "spec_mean_acceptance_length": 1 + accepted_per_draft if accepted_per_draft is not None else None,
        "spec_accepted_tokens_per_position": positions,
    }}


def _class_name(value):
    return type(value).__name__ if value is not None else None


def _backend_value(value):
    return str(getattr(value, "value", value)) if value is not None else None


def _install_on_worker(worker):
    runner = getattr(worker, "model_runner", None)
    if runner is None:
        return _unavailable("Worker has no model_runner")
    state = getattr(runner, "eplb_state", None)
    if state is None:
        return {"available": True, "eplb_instrumented": False, "reason": "EPLB state is absent"}
    if getattr(state, "_watermoe_audit_counts", None) is not None:
        return {"available": True, "eplb_instrumented": True, "already_installed": True}
    original = getattr(state, "rearrange", None)
    if not callable(original):
        return _unavailable("EPLB rearrange method is unavailable")
    counts = {"non_profile_rearrangements": 0, "completed_non_profile_rearrangements": 0}

    def audited_rearrange(*args, **kwargs):
        is_profile = kwargs.get("is_profile", args[0] if args else False)
        if not is_profile:
            counts["non_profile_rearrangements"] += 1
        result = original(*args, **kwargs)
        if not is_profile:
            counts["completed_non_profile_rearrangements"] += 1
        return result

    state._watermoe_audit_counts = counts
    state.rearrange = audited_rearrange
    return {"available": True, "eplb_instrumented": True, "already_installed": False}


def _map_record(name, model_state):
    tensor = getattr(model_state, "physical_to_logical_map", None)
    if tensor is None:
        return {"model": str(name), "available": False}
    try:
        cpu = tensor.detach().cpu().contiguous()
        return {"model": str(name), "available": True, "shape": list(cpu.shape),
                "sha256": hashlib.sha256(cpu.numpy().tobytes()).hexdigest()}
    except Exception as exc:
        return {"model": str(name), **_unavailable(f"{type(exc).__name__}: {exc}")}


def _capture_on_worker(worker):
    runner = getattr(worker, "model_runner", None)
    if runner is None:
        return _unavailable("Worker has no model_runner")
    getter = getattr(runner, "get_model", None)
    model = getter() if callable(getter) else getattr(runner, "model", None)
    layers = []
    if model is not None and callable(getattr(model, "named_modules", None)):
        for name, module in model.named_modules():
            if not hasattr(module, "moe_config") or not hasattr(module, "quant_method"):
                continue
            method = module.quant_method
            base = getattr(module, "base_quant_method", None) or getattr(method, "old_quant_method", None) or method
            kernel = getattr(method, "moe_kernel", None) or getattr(method, "kernel", None)
            layers.append({"layer": name, "quant_method": _class_name(method),
                           "base_quant_method": _class_name(base),
                           "primary_backend": _backend_value(getattr(base, "unquantized_backend", None)),
                           "experts_kernel": _class_name(getattr(kernel, "fused_experts", None)),
                           "prepare_finalize": _class_name(getattr(kernel, "prepare_finalize", None))})
    state = getattr(runner, "eplb_state", None)
    eplb = {"available": state is not None, "instrumented": False}
    if state is not None:
        counts = getattr(state, "_watermoe_audit_counts", None)
        eplb.update(instrumented=counts is not None,
                    counts=dict(counts) if counts is not None else None,
                    rearrangement_step=getattr(state, "expert_rearrangement_step", None),
                    step_interval=getattr(state, "expert_rearrangement_step_interval", None),
                    window_step=getattr(state, "expert_load_window_step", None),
                    window_size=getattr(state, "expert_load_window_size", None),
                    is_async=getattr(state, "is_async", None),
                    model_maps=[_map_record(name, model_state) for name, model_state in getattr(state, "model_states", {}).items()])
    compilation = getattr(runner, "compilation_config", None)
    scheduler = getattr(runner, "scheduler_config", None)
    cache = getattr(runner, "cache_config", None)
    return {"available": True, "rank": getattr(worker, "rank", None),
            "local_rank": getattr(worker, "local_rank", None), "model_class": _class_name(model),
            "moe_layers": layers,
            "effective_moe_backends": sorted({layer["primary_backend"] for layer in layers if layer["primary_backend"] is not None}),
            "eplb": eplb,
            "effective_engine": {
                "compilation_mode": _backend_value(getattr(compilation, "mode", None)),
                "cudagraph_mode": _backend_value(getattr(compilation, "cudagraph_mode", None)),
                "cudagraph_capture_sizes": list(getattr(compilation, "cudagraph_capture_sizes", None) or []),
                "enable_chunked_prefill": getattr(scheduler, "enable_chunked_prefill", None),
                "long_prefill_token_threshold": getattr(scheduler, "long_prefill_token_threshold", None),
                "max_num_batched_tokens": getattr(scheduler, "max_num_batched_tokens", None),
                "kv_cache_dtype": getattr(cache, "cache_dtype", None),
                "enable_prefix_caching": getattr(cache, "enable_prefix_caching", None),
            },
            "evidence_limits": {
                "chunked_prefill": "Resolved configuration only; partial-prefill events were not counted",
                "cuda_graph": "Resolved configuration only; runtime graph replays were not counted",
                "moe_backend": "Primary selected backend; shape-specific runtime fallbacks may occur",
                "eplb": "Counts policy rearrange calls, not number of moved expert tensors; compare mapping hashes separately",
            }}


def _worker_rpc(llm, method_name):
    rpc = getattr(llm, "collective_rpc", None)
    if not callable(rpc):
        return [_unavailable("LLM.collective_rpc is unavailable")]
    try:
        return rpc(method_name)
    except Exception as exc:
        return [_unavailable(f"{type(exc).__name__}: {exc}")]


def install_worker_audit(llm):
    """Install an idempotent counter around EPLB's outer policy method."""
    return _worker_rpc(llm, "watermoe_install_audit")


def capture_worker_audit(llm) -> list:
    """Return small CPU metadata from every worker, outside generation timing."""
    return _worker_rpc(llm, "watermoe_capture_audit")
