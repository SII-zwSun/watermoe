"""Native vLLM engine path, with capability checks before model loading."""
from __future__ import annotations

import copy
from importlib.metadata import version
import time

from ..config import fingerprint


def capabilities(deployment, algorithm, *, generation=True):
    reasons = []
    spec_options = deployment.get("speculative", {})
    native_water = algorithm.name == "spec_water"
    if generation:
        sample = deployment.get("sampling", {})
        if getattr(algorithm, "requires_greedy_sampling", False) or getattr(algorithm, "sampling_temperature_in_processor", False):
            if sample.get("temperature", 1.0) != algorithm.config.get("temperature", 1.0) or sample.get("top_p", 1.0) != 1 or sample.get("top_k", 0) != 0:
                reasons.append(f"{algorithm.name} requires matching algorithm/sampling temperature, top_p=1, top_k=0")
        if algorithm.kind == "speculative" and not spec_options.get("enabled"):
            reasons.append("watermark-tradeoff requires enabled speculative decoding and an explicit draft model")
        if spec_options.get("method") == "tradeoff" and algorithm.kind != "speculative":
            reasons.append("speculative.method=tradeoff requires algorithm.name=watermark_tradeoff")
    if deployment["backend"] == "hf":
        if native_water and generation:
            reasons.append("spec_water requires the native vllm backend")
        if deployment["engine"].get("kv_cache_dtype", "auto") != "auto":
            reasons.append("HF reference backend does not implement KV quantization")
        if generation and algorithm.kind == "semantic" and deployment.get("placement", "target") != "target":
            reasons.append("Semantic rejection is a target sentence filter; draft/both semantic placement has no implemented normalized proposal law")
        return reasons
    spec = deployment.get("speculative", {}).get("enabled", False) and generation
    if spec and algorithm.kind == "token":
        reasons.append("vLLM 0.19.1 rejects custom logits processors with speculation; use generation.backend=hf for the explicit reference experiment")
    if spec and algorithm.kind == "semantic":
        reasons.append("Sentence rejection with native speculative generation is not implemented")
    if generation and algorithm.kind == "speculative" and not native_water:
        reasons.append("watermark-tradeoff changes rejection/coupling and needs the HF reference backend")
    if generation and native_water:
        if spec_options.get("method") not in ("standard", "draft_model", "tradeoff"):
            reasons.append("spec_water requires an explicit draft_model")
        engine = deployment["engine"]
        if any(engine.get(k, 1) != 1 for k in ("tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size")):
            reasons.append("spec_water currently requires TP=PP=DP=1")
        if engine.get("async_scheduling") or not engine.get("enforce_eager", True):
            reasons.append("spec_water requires synchronous eager execution")
        if engine.get("logits_processors"):
            reasons.append("spec_water cannot combine custom logits processors")
    if spec and deployment.get("placement", "target") != "target":
        reasons.append("Native WaterMoE speculation currently applies routing watermark to the target only; use HF reference for draft/both placement")
    if algorithm.kind == "routing" and deployment["engine"].get("quantization"):
        reasons.append("Native WaterMoE quantized-weight routing requires a model-specific validated adapter; dtype and FP8 KV experiments are supported")
    if generation and algorithm.name == "reasonmark":
        # ReasonMark needs model embeddings; its class can load explicitly
        # configured assets, but must never fabricate random embeddings.
        if not algorithm.config.get("embedding_path"):
            reasons.append("vLLM ReasonMark requires explicit embedding_path for semantic alignment; HF reference exposes model embeddings")
    return reasons


def engine_options(deployment, algorithm, *, watermark=False, scoring=False, seed=42):
    from ... import SUPPORTED_VLLM
    options = copy.deepcopy(deployment["engine"])
    options.update(model=deployment["model"], tokenizer=deployment.get("tokenizer") or deployment["model"],
                   seed=seed, trust_remote_code=deployment.get("trust_remote_code", False),
                   logprobs_mode="raw_logprobs")
    options.setdefault("max_num_seqs", 8)
    options.setdefault("gpu_memory_utilization", 0.9)
    spec = deployment.get("speculative", {})
    if not scoring and spec.get("enabled"):
        method = spec["method"]
        native = {"method": "draft_model" if method == "standard" or algorithm.name == "spec_water" else method,
                  "num_speculative_tokens": spec["num_tokens"], "rejection_sample_method": "strict"}
        if method in ("ngram", "ngram_gpu"):
            native.update(spec.get("native", {}))
        else:
            native["model"] = deployment["draft"]["model"]
            draft_engine = deployment["draft"].get("engine", {})
            unsupported = set(draft_engine) - {"dtype", "quantization"}
            if unsupported:
                raise ValueError(f"Unsupported native draft options: {sorted(unsupported)}")
            if draft_engine.get("dtype"):
                if draft_engine["dtype"] != deployment["engine"].get("dtype", "auto"):
                    raise ValueError("vLLM 0.19.1 draft dtype inherits target dtype; use HF reference for independently selected draft dtype")
            if draft_engine.get("quantization"):
                native["quantization"] = draft_engine["quantization"]
        options["speculative_config"] = native
        if algorithm.name == "spec_water":
            native["disable_padded_drafter_batch"] = True
            options.update(async_scheduling=False, enforce_eager=True)
            if watermark:
                options.setdefault("additional_config", {})["spec_water"] = algorithm.native_config
    if scoring:
        options.pop("speculative_config", None)
        options["enable_prefix_caching"] = False
        options["kv_sharing_fast_prefill"] = False
        # vLLM profiles decode logits, but prompt_logprobs projects every
        # prefill token to the full FP32 vocabulary. Qwen3's 8062 x 151936
        # log_softmax alone needed 4.56 GiB and exhausted a 140 GiB H200.
        # Chunk prefill within vLLM so its KV retains the complete context.
        # This is an execution limit, independent of request batch/output caps.
        options["max_num_batched_tokens"] = min(options.get("max_num_batched_tokens") or 1024, 1024)
        options["max_num_seqs"] = min(options["max_num_seqs"], options["max_num_batched_tokens"])
        options["enable_chunked_prefill"] = True
    if algorithm.kind == "routing":
        from ...config import DEFAULTS, engine_kwargs, merge
        family = deployment.get("model_family", "auto")
        if family == "auto":
            raise ValueError("WaterMoE requires an explicit model_family: qwen3_moe/deepseek_moe/phimoe/qwen2_moe")
        from ...core import CoreConfig
        routing = {key: value for key, value in algorithm.config.items() if key in CoreConfig.__dataclass_fields__}
        old = merge(DEFAULTS, {"model": deployment["model"], "model_family": family,
                              "trust_remote_code": deployment.get("trust_remote_code", False),
                              "seed": seed, "engine": deployment["engine"], "watermark": routing})
        # Routing engine guards still apply. No unsupported weight quantization
        # or pipeline transport is enabled by bypassing the legacy validator.
        from ...config import validate
        validate(old)
        adapted = engine_kwargs(old, "watermarked" if watermark else "clean", scoring=scoring)
        adapted.update(options)
        options = adapted
    if watermark and algorithm.kind == "token" and not scoring:
        options["logits_processors"] = ["watermoe_vllm.toolkit.backends.vllm_logits:ToolkitLogitsProcessor"]
    options.setdefault("additional_config", {})
    options["additional_config"]["watermoe_toolkit"] = fingerprint({"algorithm": algorithm.fingerprint, "watermark": watermark, "scoring": scoring})
    return options


def validate_custom_logits_processors(options):
    """Use the worker's actual loader before allocating model/GPU resources.

    EngineArgs accepts opaque strings here; binding its signature alone cannot
    check vLLM's module:Class naming or the LogitsProcessor subclass contract.
    """
    paths = options.get("logits_processors")
    if not paths:
        return []
    from vllm.v1.sample.logits_processor import _load_custom_logitsprocs
    classes = _load_custom_logitsprocs(paths)
    return [f"{cls.__module__}:{cls.__qualname__}" for cls in classes]


def validate_routing_workers(statuses, expected_workers, expected_gates):
    """Replicated TP routers must install identical complete expert maps."""
    if len(statuses) != expected_workers:
        raise RuntimeError("WaterMoE worker count does not match tensor_parallel_size")
    if any(item.get("adapted_gates") != expected_gates or len(item.get("maps", [])) != expected_gates for item in statuses):
        raise RuntimeError(f"WaterMoE workers must adapt exactly {expected_gates} gates")
    if len({fingerprint(item["maps"]) for item in statuses}) != 1:
        raise RuntimeError("WaterMoE expert maps differ between tensor-parallel workers")


class VLLMBackend:
    def __init__(self, deployment, algorithm, *, seed=42, generation=False):
        from ..tokenization import load_tokenizer
        self.deployment, self.algorithm = deployment, algorithm
        self.seed, self.generation = seed, generation
        self.tokenizer = load_tokenizer(deployment)
        algorithm.tokenizer = self.tokenizer
        self.llm, self.mode = None, None
        self.metadata = {"backend": "vllm", "native_vllm": True,
                         "performance_kind": "offline_engine_wall_time", "deployment": deployment}

    def _build(self, watermark, *, scoring=False, entropies=False):
        import torch
        from ... import SUPPORTED_VLLM, register
        if version("vllm").split("+")[0] != SUPPORTED_VLLM:
            raise RuntimeError(f"Toolkit native adapter requires vllm=={SUPPORTED_VLLM}")
        if not torch.cuda.is_available():
            raise RuntimeError("No visible CUDA GPU; native vLLM experiments cannot execute")
        state = (watermark, scoring, entropies)
        if self.llm is not None:
            if self.mode != state:
                raise RuntimeError("Use separate processes for different routing/cache modes")
            return self.llm
        issues = capabilities(self.deployment, self.algorithm, generation=not scoring)
        if issues:
            raise ValueError("; ".join(issues))
        options = engine_options(self.deployment, self.algorithm, watermark=watermark, scoring=scoring, seed=self.seed)
        if self.algorithm.name == "spec_water" and not scoring:
            from ..tokenization import load_tokenizer, tokenizer_identity
            draft = {**self.deployment, **self.deployment["draft"]}
            if tokenizer_identity(load_tokenizer(draft)) != tokenizer_identity(self.tokenizer):
                raise ValueError("spec_water requires identical target/draft token IDs and tokenizer definitions")
            vocab = self.tokenizer.get_vocab()
            if set(vocab.values()) != set(range(len(self.tokenizer))):
                raise ValueError("spec_water currently requires contiguous tokenizer IDs")
            if watermark:
                options["additional_config"]["spec_water"]["vocab_size"] = len(self.tokenizer)
            from ...spec_water import register as register_spec_water
            register_spec_water()
            import os
            if os.environ.get("VLLM_PLUGINS"):
                names = os.environ["VLLM_PLUGINS"].split(",")
                os.environ["VLLM_PLUGINS"] = ",".join(dict.fromkeys([*names, "spec_water"]))
            from importlib.metadata import entry_points
            if not any(ep.name == "spec_water" for ep in entry_points(group="vllm.general_plugins")):
                raise RuntimeError("Install project with pip install -e . --no-deps before spec_water worker startup")
        validate_custom_logits_processors(options)
        if entropies:
            options["max_logprobs"] = -1
        if self.algorithm.kind == "routing":
            register()
            from importlib.metadata import entry_points
            if not any(ep.name == "watermoe" for ep in entry_points(group="vllm.general_plugins")):
                raise RuntimeError("Install project with pip install -e . --no-deps before worker startup")
        from vllm import LLM
        started = time.monotonic()
        self.llm, self.mode = LLM(**options), state
        self.metadata.update(engine_options=options, engine_init_seconds=time.monotonic() - started,
                             vllm_version=version("vllm"), torch_version=torch.__version__,
                             devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
        if self.algorithm.kind == "routing":
            statuses = self.llm.collective_rpc("watermoe_routing_status")
            import json
            from pathlib import Path
            from ...profiles import moe_layer_indices
            model_config = json.loads((Path(self.deployment["model"]) / "config.json").read_text())
            expected_gates = len(moe_layer_indices(model_config)) if watermark else 0
            validate_routing_workers(statuses, options.get("tensor_parallel_size", 1), expected_gates)
            self.metadata["routing_status"] = statuses
        return self.llm

    def generate(self, rows, *, watermark):
        from vllm import SamplingParams
        for row in rows:
            requested = dict(self.deployment, sampling=row["sampling"])
            issues = capabilities(requested, self.algorithm)
            if issues:
                raise ValueError("; ".join(issues))
        llm = self._build(watermark and self.algorithm.kind != "semantic")
        if watermark and self.algorithm.kind == "semantic":
            results = []
            for row in rows:
                def sample(context, *, seed, max_tokens, min_tokens=0, stop_at_sentence=True):
                    floor = max(min_tokens, row["sampling"]["min_tokens"] - (len(context) - len(row["prompt_token_ids"])), 0)
                    return self.sample(context, seed=seed, max_tokens=max_tokens, min_tokens=min(floor, max_tokens),
                        stop_at_sentence=stop_at_sentence, sampling=row["sampling"])
                results.append(self.algorithm.generate(row["prompt_token_ids"], sample,
                    min_tokens=row["sampling"]["min_tokens"], max_tokens=row["sampling"]["max_tokens"], seed=row["seed"]))
            return results
        params = []
        for row in rows:
            options = dict(row["sampling"], seed=row["seed"])
            if watermark and self.algorithm.kind == "token":
                if self.algorithm.requires_greedy_sampling or getattr(self.algorithm, "sampling_temperature_in_processor", False):
                    expected = self.algorithm.config.get("temperature", 1.0)
                    if options["temperature"] != expected or options.get("top_p", 1) != 1 or options.get("top_k", 0) != 0:
                        raise ValueError(f"{self.algorithm.name} requires matching algorithm/sampling temperature, top_p=1 and top_k=0")
                    options["temperature"] = 0.0 if self.algorithm.requires_greedy_sampling else 1.0
                options["extra_args"] = {"watermoe_toolkit": {"name": self.algorithm.name,
                    "config": self.algorithm.config, "deployment": self.deployment}}
            params.append(SamplingParams(**options))
        from ...engine_audit import capture_metrics, metric_delta
        before = capture_metrics(llm)
        started = time.monotonic()
        responses = []
        batch_size = self.deployment.get("batch_size") or max(1, len(rows))
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            current = llm.generate([{"prompt_token_ids": row["prompt_token_ids"]} for row in batch],
                                   params[start:start + batch_size], use_tqdm=True)
            if len(current) != len(batch):
                raise RuntimeError("vLLM returned a different number of responses than submitted requests")
            responses.extend(current)
        elapsed = time.monotonic() - started
        tokens = sum(len(item.outputs[0].token_ids) for item in responses)
        self.metadata.update(generation_wall_seconds=elapsed, output_tokens=tokens,
            tokens_per_second=tokens / elapsed if elapsed > 0 else None,
            engine_metrics=metric_delta(before, capture_metrics(llm)),
            request_batch_size=batch_size, submitted_requests=len(rows),
            submission_batches=(len(rows) + batch_size - 1) // batch_size)
        return [{"token_ids": list(item.outputs[0].token_ids), "text": item.outputs[0].text,
                 "finished": item.outputs[0].finish_reason == "stop", "finish_reason": item.outputs[0].finish_reason,
                 "metadata": {"performance_kind": "offline_engine_wall_time"}} for item in responses]

    def sample(self, context, *, seed, max_tokens, min_tokens=0, stop_at_sentence=True, sampling=None):
        """Sentence sampling with EOS minimum independent of sentence boundaries."""
        from vllm import SamplingParams
        from .sampling import sentence_end
        llm = self._build(False)
        options_base = sampling or {"temperature": 1., "top_p": 1., "top_k": 0, "ignore_eos": False}
        ids, stopped = [], False
        while len(ids) < max_tokens:
            options = dict(options_base, min_tokens=int(len(ids) < min_tokens), max_tokens=1, seed=seed + len(ids))
            response = llm.generate([{"prompt_token_ids": context + ids}], SamplingParams(**options), use_tqdm=False)[0].outputs[0]
            if not response.token_ids:
                raise RuntimeError("Sentence sampler did not make token progress")
            ids.extend(response.token_ids)
            stopped = response.finish_reason == "stop" and not options.get("ignore_eos", False)
            if stopped or stop_at_sentence and sentence_end(self.tokenizer, ids):
                break
        return {"token_ids": ids, "text": self.tokenizer.decode(ids, skip_special_tokens=True),
                "finished": stopped, "finish_reason": "stop" if stopped else "length" if len(ids) >= max_tokens else "sentence"}

    def evidence(self, rows, *, routing_mode=False, entropies=False):
        import math
        from vllm import SamplingParams
        from ...io import observed_logprobs
        from ..detection import DetectionContext
        contexts = [DetectionContext.from_record(row) for row in rows]
        llm = self._build(routing_mode, scoring=True, entropies=entropies)
        results = [{"logprobs": [], "token_entropies": []} for _ in contexts]
        active = [(i, context) for i, context in enumerate(contexts) if context.generated_token_ids]
        batch_size = self.deployment.get("batch_size") or 1
        for start in range(0, len(active), batch_size):
            batch = active[start:start + batch_size]
            if any(len(context.input_ids) + 1 > self.deployment["engine"].get("max_model_len", 4096) for _, context in batch):
                raise ValueError("Teacher-forced sequence + 1 exceeds detection max_model_len")
            outputs = llm.generate([{"prompt_token_ids": context.input_ids} for _, context in batch],
                SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=-1 if entropies else 1), use_tqdm=False)
            if len(outputs) != len(batch):
                raise RuntimeError("vLLM evidence responses must align with submitted contexts")
            for (index, context), output in zip(batch, outputs):
                values = observed_logprobs(output.prompt_logprobs, context.input_ids, context.prompt_length)
                entropy = None
                if entropies:
                    entropy = []
                    expected = getattr(self.tokenizer, "vocab_size", len(self.tokenizer))
                    for entry in output.prompt_logprobs[context.prompt_length:]:
                        if entry is None or len(entry) < expected:
                            raise RuntimeError("EWD requires full distributions; vLLM returned truncated prompt logprobs")
                        lp = [float(item.logprob) for item in entry.values()]
                        z = getattr(self.algorithm, "spike_entropy_z", None)
                        if z is None:
                            raise ValueError("Algorithm has no spike entropy parameter")
                        entropy.append(math.fsum(math.exp(value) / (1 + z * math.exp(value)) for value in lp if math.isfinite(value)))
                results[index] = {"logprobs": values, "token_entropies": entropy}
        return results

    def close(self):
        # Worker subprocess exit owns complete GPU resource cleanup.
        pass
