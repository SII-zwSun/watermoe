"""Version-guarded worker hooks for vLLM 0.19.1 (no site-packages edits).

vLLM has no public custom rejection-sampler registration API in this version.
The general plugin installs two reversible Python class hooks; inactive engines
delegate unchanged. Model forward passes, scheduling and KV rollback stay in
vLLM. Sampling is eager PyTorch and synchronizes with the host.
"""
from __future__ import annotations

from functools import wraps
from importlib.metadata import version
from types import MethodType


def validate_engine(options, speculative):
    from .core import SpecWater
    config = dict(options)
    name = config.pop("algorithm")
    algorithm = SpecWater(name, **config)
    if speculative is None or speculative.method != "draft_model":
        raise ValueError("spec_water requires speculative_config.method=draft_model")
    if not speculative.disable_padded_drafter_batch:
        raise ValueError("spec_water requires disable_padded_drafter_batch=true")
    if getattr(speculative, "parallel_drafting", False):
        raise ValueError("spec_water requires sequential drafting")
    return algorithm


def validate_sampling(params):
    if params.temperature <= 0:
        raise ValueError("spec_water requires stochastic sampling temperature > 0")
    for field, default in (("presence_penalty", 0), ("frequency_penalty", 0),
                           ("repetition_penalty", 1), ("min_p", 0)):
        if getattr(params, field, default) != default:
            raise ValueError(f"spec_water does not implement {field}")
    for field in ("logprobs", "allowed_token_ids", "logit_bias", "structured_outputs"):
        if getattr(params, field, None) is not None:
            raise ValueError(f"spec_water does not implement {field}")
    if getattr(params, "bad_words", None):
        raise ValueError("spec_water does not implement bad_words")


def state(runner):
    config = (runner.vllm_config.additional_config or {}).get("spec_water")
    if not config or config.get("algorithm", "none") == "none":
        return None
    if not hasattr(runner, "_spec_water_state"):
        parallel = runner.vllm_config.parallel_config
        if parallel.pipeline_parallel_size != 1 or parallel.tensor_parallel_size != 1 or parallel.data_parallel_size != 1:
            raise ValueError("spec_water currently requires TP=PP=DP=1")
        if runner.use_async_scheduling:
            raise ValueError("spec_water requires async_scheduling=false")
        if not runner.vllm_config.model_config.enforce_eager:
            raise ValueError("spec_water requires enforce_eager=true")
        if runner.vllm_config.model_config.is_multimodal_model:
            raise ValueError("spec_water currently supports text-only models")
        if runner.vllm_config.lora_config is not None:
            raise ValueError("spec_water does not support LoRA")
        runner._spec_water_state = {"algorithm": validate_engine(config, runner.speculative_config), "drafts": {}}
    return runner._spec_water_state


def sample(runner, logits, metadata, plugin_state):
    import torch
    from vllm.v1.outputs import SamplerOutput
    from .core import probabilities
    algorithm = plugin_state["algorithm"]
    if algorithm.vocab_size is not None:
        if logits.shape[-1] < algorithm.vocab_size:
            raise ValueError("Model logits have fewer entries than the tokenizer")
        logits = logits[..., :algorithm.vocab_size]
    requests = [runner.requests[key] for key in runner.input_batch.req_ids]
    width = 1 if metadata is None else metadata.max_spec_len + 1
    output = torch.full((len(requests), width), -1, dtype=torch.int32, device=logits.device)
    draft_ids = [] if metadata is None else metadata.draft_token_ids.tolist()
    target_indices = [] if metadata is None else metadata.target_logits_indices.tolist()
    bonus_indices = [] if metadata is None else metadata.bonus_logits_indices.tolist()
    offset = 0
    for index, request in enumerate(requests):
        params = request.sampling_params
        validate_sampling(params)
        if request.prompt_token_ids is None:
            raise ValueError("spec_water needs prompt token IDs, not prompt embeddings")
        prompt, generated = request.prompt_token_ids, list(request.output_token_ids)
        generator = runner.input_batch.sampling_metadata.generators.get(index)
        count = 0 if metadata is None else metadata.num_draft_tokens[index]
        cache = plugin_state["drafts"].get(request.req_id)
        if count:
            if cache is None or cache["context"] != tuple(prompt + generated) or len(cache["q"]) < count:
                raise RuntimeError("Missing/stale speculative watermark draft probabilities")
            if cache["tokens"][:count] != draft_ids[offset:offset + count]:
                raise RuntimeError("Draft IDs and watermark probability cache differ")
        accepted_all = True
        for step in range(count):
            p = probabilities(logits[target_indices[offset + step]], params, len(generated))
            token, accepted = algorithm.step(p, cache["q"][step], draft_ids[offset + step],
                                             prompt, generated, generator)
            output[index, step] = token
            generated.append(token)
            if not accepted:
                accepted_all = False
                break
        if accepted_all:
            bonus_index = index if metadata is None else bonus_indices[index]
            p = probabilities(logits[bonus_index], params, len(generated))
            output[index, count] = algorithm.bonus(p, prompt, generated, generator)
        offset += count
    # Verification consumes the previous proposal. Keeping no historical tensors
    # bounds device memory across completion, cancellation and preemption.
    plugin_state["drafts"].clear()
    return SamplerOutput(sampled_token_ids=output, logprobs_tensors=None)


def propose(runner, original, args, kwargs, plugin_state):
    from .core import probabilities
    import torch
    algorithm = plugin_state["algorithm"]
    requests = [runner.requests[key] for key in runner.input_batch.req_ids]
    contexts = [list(request.output_token_ids) for request in requests]
    caches = {}
    for request in requests:
        validate_sampling(request.sampling_params)
        caches[request.req_id] = {"context": tuple(request.prompt_token_ids + request.output_token_ids),
                                  "q": [], "tokens": []}
    drafter = runner.drafter
    # This call occurs after synchronous bookkeeping: request.output_token_ids
    # already includes the accepted/recovered/bonus tokens from this iteration.
    previous = drafter.__dict__.get("_greedy_sample")

    def draft_sample(self, hidden_states):
        logits = self.model.compute_logits(hidden_states)
        if algorithm.vocab_size is not None:
            if logits.shape[-1] < algorithm.vocab_size:
                raise ValueError("Draft logits have fewer entries than the tokenizer")
            logits = logits[..., :algorithm.vocab_size]
        if logits.shape[0] != len(requests):
            raise RuntimeError("Unexpected padded/tree draft batch in spec_water")
        tokens = []
        for index, request in enumerate(requests):
            generated = contexts[index]
            q = probabilities(logits[index], request.sampling_params, len(generated))
            q_wm = algorithm.reweight(q, request.prompt_token_ids, generated)
            generator = runner.input_batch.sampling_metadata.generators.get(index)
            token = algorithm.sample(q_wm, generator)
            cache = caches[request.req_id]
            cache["q"].append(q.detach())
            cache["tokens"].append(token)
            generated.append(token)
            tokens.append(token)
        return torch.tensor(tokens, dtype=torch.int32, device=logits.device)

    drafter._greedy_sample = MethodType(draft_sample, drafter)
    try:
        result = original(runner, *args, **kwargs)
        plugin_state["drafts"] = caches
        return result
    finally:
        if previous is None:
            del drafter._greedy_sample
        else:
            drafter._greedy_sample = previous


def install():
    if version("vllm").split("+")[0] != "0.19.1":
        raise RuntimeError("spec_water plugin requires vllm==0.19.1")
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    if getattr(GPUModelRunner, "_spec_water_installed", False):
        return
    original_sample = GPUModelRunner._sample
    original_propose = GPUModelRunner.propose_draft_token_ids

    @wraps(original_sample)
    def sample_hook(self, logits, spec_decode_metadata):
        plugin_state = state(self)
        if plugin_state is None:
            return original_sample(self, logits, spec_decode_metadata)
        return sample(self, logits, spec_decode_metadata, plugin_state)

    @wraps(original_propose)
    def propose_hook(self, *args, **kwargs):
        plugin_state = state(self)
        if plugin_state is None:
            return original_propose(self, *args, **kwargs)
        return propose(self, original_propose, args, kwargs, plugin_state)

    GPUModelRunner._sample = sample_hook
    GPUModelRunner.propose_draft_token_ids = propose_hook
    GPUModelRunner._spec_water_installed = True


def uninstall():
    """Restore class hooks for embedding applications and tests."""
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    if getattr(GPUModelRunner, "_spec_water_installed", False):
        GPUModelRunner._sample = GPUModelRunner._sample.__wrapped__
        GPUModelRunner.propose_draft_token_ids = GPUModelRunner.propose_draft_token_ids.__wrapped__
        del GPUModelRunner._spec_water_installed
