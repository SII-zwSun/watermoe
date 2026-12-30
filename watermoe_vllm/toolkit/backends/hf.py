"""Explicit Hugging Face correctness/reference backend, never a speed benchmark.

Full-context recomputation makes rejection rollback and router-state semantics
auditable. This backend does not claim native vLLM KV-cache/speculation speedups.
"""
from __future__ import annotations

import copy
import time

from .sampling import distribution, sentence_end, strict_rejection_step, watermark_distribution


def load_model(deployment):
    import torch
    from transformers import AutoModelForCausalLM
    engine = deployment["engine"]
    allowed = {"dtype", "device", "device_map", "attn_implementation", "quantization_config",
               "max_model_len", "enforce_eager", "enable_prefix_caching"}
    unknown = set(engine) - allowed
    if unknown:
        raise ValueError(f"HF reference backend cannot apply engine options {sorted(unknown)}; use vllm for KV/cache optimizations")
    if engine.get("enable_prefix_caching"):
        raise ValueError("HF reference backend does not implement prefix caching")
    if engine.get("enforce_eager") is False:
        raise ValueError("HF reference backend does not implement CUDA graphs or compiled generation")
    dtype = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}.get(engine.get("dtype"), engine.get("dtype", "auto"))
    options = {"local_files_only": True, "trust_remote_code": deployment.get("trust_remote_code", False),
               "dtype": dtype if dtype == "auto" else getattr(torch, dtype)}
    for key in ("device_map", "attn_implementation"):
        if key in engine:
            options[key] = engine[key]
    if engine.get("quantization_config"):
        from transformers import BitsAndBytesConfig
        options["quantization_config"] = BitsAndBytesConfig(**engine["quantization_config"])
    model = AutoModelForCausalLM.from_pretrained(deployment["model"], **options).eval()
    if "device_map" not in options and "quantization_config" not in options:
        requested_device = engine.get("device")
        if requested_device is None:
            requested_device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(requested_device)
    return model


class HFBackend:
    def __init__(self, deployment, algorithm, *, seed=42, generation=False):
        import torch
        from ..tokenization import load_tokenizer
        self.deployment = deployment
        self.seed = seed
        self.tokenizer = load_tokenizer(deployment)
        self.model = load_model(deployment)
        self.algorithm = algorithm
        self.algorithm.tokenizer = self.tokenizer
        self.algorithm.model = self.model
        self.algorithm.device = str(self.device)
        self.routing = None
        if algorithm.kind == "routing":
            from .hf_routing import HFRoutingAdapter
            self.routing = HFRoutingAdapter(self.model, algorithm.config)
        self.draft_model, self.draft_routing, self.draft_algorithm = None, None, None
        if generation and deployment["speculative"]["enabled"]:
            spec = deployment["speculative"]
            if spec["method"] in ("ngram", "ngram_gpu"):
                raise ValueError("ngram speculation uses the native vLLM backend")
            draft = copy.deepcopy(deployment)
            draft.update(deployment["draft"])
            draft["engine"] = deployment["draft"].get("engine", {"dtype": deployment["engine"].get("dtype", "auto")})
            self.draft_model = load_model(draft)
            draft_tokenizer = load_tokenizer(draft)
            if draft_tokenizer.get_vocab() != self.tokenizer.get_vocab():
                raise ValueError("Speculative target and draft must have the same token-to-ID vocabulary")
            if self.draft_model.config.vocab_size != self.model.config.vocab_size:
                raise ValueError("Speculative target and draft model vocab_size differ")
            from ..algorithms.registry import create_watermark
            self.draft_algorithm = create_watermark(algorithm.name, algorithm.config,
                tokenizer=draft_tokenizer, model=self.draft_model,
                device=str(next(self.draft_model.parameters()).device))
            if self.routing:
                self.draft_routing = HFRoutingAdapter(self.draft_model, algorithm.config)
        eos = getattr(self.model.generation_config, "eos_token_id", None)
        if eos is None:
            eos = self.tokenizer.eos_token_id
        self.eos_ids = [eos] if isinstance(eos, int) else list(eos or [])
        self.metadata = {"backend": "hf", "performance_kind": "reference_full_context_recomputation",
                         "deployment": deployment, "device": str(self.device),
                         "torch_version": torch.__version__, "native_vllm": False}

    @property
    def device(self):
        return next(self.model.parameters()).device

    def _forward(self, ids, *, model=None, hidden=False):
        import torch
        model = model or self.model
        device = next(model.parameters()).device
        max_len = self.deployment["engine"].get("max_model_len", getattr(model.config, "max_position_embeddings", 4096))
        if model is self.draft_model:
            max_len = min(max_len, (self.deployment.get("draft") or {}).get("engine", {}).get("max_model_len", getattr(model.config, "max_position_embeddings", max_len)))
        if not ids or len(ids) > max_len:
            raise ValueError(f"Context length {len(ids)} exceeds {max_len} or is empty")
        with torch.inference_mode():
            return model(input_ids=torch.tensor([ids], device=device), use_cache=False,
                         output_hidden_states=hidden, return_dict=True)

    def _logits(self, prompt, generated, *, model=None, watermark=False):
        import torch
        logits = self._forward(prompt + generated, model=model).logits[0, -1].float()
        if watermark and self.algorithm.kind == "token":
            logits = self.algorithm.apply_logits(prompt, generated, logits)
        return logits

    def _set_routing(self, watermark):
        placement = self.deployment.get("placement", "target")
        if self.routing:
            self.routing.enabled = watermark and placement in ("target", "both")
        if self.draft_routing:
            self.draft_routing.enabled = watermark and placement in ("draft", "both")

    def generate_one(self, prompt_ids, sampling, *, watermark, seed, stop_at_sentence=False):
        import torch
        self._set_routing(watermark)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        generated, proposed_count, accepted_count, verified_count = [], 0, 0, 0
        placement = self.deployment.get("placement", "target")
        spec = self.deployment.get("speculative", {"enabled": False})
        started = time.monotonic()
        target_wm = watermark and placement in ("target", "both")
        draft_wm = watermark and placement in ("draft", "both")

        def finished():
            if not generated:
                return False
            eos = generated[-1] in self.eos_ids and not sampling.get("ignore_eos")
            boundary = stop_at_sentence and sentence_end(self.tokenizer, generated)
            return len(generated) >= sampling["max_tokens"] or boundary or (len(generated) >= sampling["min_tokens"] and eos)

        while len(generated) < sampling["max_tokens"]:
            if not spec["enabled"]:
                logits = self._logits(prompt_ids, generated)
                probs = watermark_distribution(logits, sampling, len(generated), self.eos_ids,
                    self.algorithm, prompt_ids, generated, watermark=target_wm and self.algorithm.kind == "token")
                generated.append(int(torch.multinomial(probs.cpu(), 1, generator=generator)))
                if finished():
                    break
                continue
            proposals, q_values = [], []
            remaining = sampling["max_tokens"] - len(generated)
            for _ in range(min(spec["num_tokens"], remaining)):
                logits = self._logits(prompt_ids, generated + proposals, model=self.draft_model)
                q = distribution(logits, sampling, len(generated) + len(proposals), self.eos_ids).cpu()
                proposal_q = self.algorithm.draft_distribution(q, prompt_ids, generated + proposals) if watermark and self.algorithm.kind == "speculative" else watermark_distribution(
                    logits, sampling, len(generated) + len(proposals), self.eos_ids,
                    getattr(self, "draft_algorithm", None) or self.algorithm, prompt_ids, generated + proposals, watermark=draft_wm and self.algorithm.kind == "token").cpu()
                token = int(torch.multinomial(proposal_q, 1, generator=generator))
                proposals.append(token)
                q_values.append(q if watermark and self.algorithm.kind == "speculative" else proposal_q)
                if token in self.eos_ids and not sampling.get("ignore_eos"):
                    break
            proposed_count += len(proposals)
            prefix_count = len(generated)
            all_logits = self._forward(prompt_ids + generated + proposals).logits[0].float()
            all_accepted = True
            for i, (token, q) in enumerate(zip(proposals, q_values)):
                raw = all_logits[len(prompt_ids) + prefix_count - 1 + i]
                p = watermark_distribution(raw, sampling, len(generated), self.eos_ids,
                    self.algorithm, prompt_ids, generated, watermark=target_wm and self.algorithm.kind == "token").cpu()
                if watermark and self.algorithm.kind == "speculative":
                    committed, accepted = self.algorithm.speculative_step(
                        p, q, token, prompt_ids=prompt_ids, generated_ids=generated, generator=generator)
                else:
                    committed, accepted = strict_rejection_step(p, q, token, generator=generator)
                verified_count += 1
                accepted_count += int(accepted)
                generated.append(committed)
                if finished():
                    all_accepted = False
                    break
                if not accepted:
                    all_accepted = False
                    break
            if finished():
                break
            if all_accepted and len(generated) < sampling["max_tokens"]:
                raw = all_logits[len(prompt_ids) + len(generated) - 1]
                if watermark and self.algorithm.kind == "speculative":
                    clean_p = distribution(raw, sampling, len(generated), self.eos_ids).cpu()
                    p = self.algorithm.draft_distribution(clean_p, prompt_ids, generated)
                else:
                    p = watermark_distribution(raw, sampling, len(generated), self.eos_ids,
                        self.algorithm, prompt_ids, generated, watermark=target_wm and self.algorithm.kind == "token")
                generated.append(int(torch.multinomial(p.cpu(), 1, generator=generator)))
                if finished():
                    break
        is_eos = bool(generated and generated[-1] in self.eos_ids and not sampling.get("ignore_eos"))
        return {"token_ids": generated, "text": self.tokenizer.decode(generated, skip_special_tokens=True),
                "finished": is_eos, "finish_reason": "stop" if is_eos else "length" if len(generated) == sampling["max_tokens"] else "sentence",
                "metadata": {"elapsed_seconds": time.monotonic() - started, "proposed_tokens": proposed_count,
                             "verified_proposals": verified_count, "accepted_proposals": accepted_count,
                             "acceptance_rate": accepted_count / verified_count if verified_count else None,
                             "performance_kind": "reference_full_context_recomputation",
                             "draft_only_preserves_clean_target": watermark and placement == "draft" and self.algorithm.kind != "speculative"}}

    def generate(self, rows, *, watermark):
        from .vllm import capabilities
        for row in rows:
            issues = capabilities(dict(self.deployment, sampling=row["sampling"]), self.algorithm)
            if issues:
                raise ValueError("; ".join(issues))
        results = []
        started = time.monotonic()
        for index, row in enumerate(rows):
            sampling = row["sampling"]
            seed = row.get("seed", self.seed + index)
            if watermark and self.algorithm.kind == "semantic":
                def sample(context, *, seed, max_tokens, min_tokens=0, stop_at_sentence=True):
                    floor = max(min_tokens, sampling["min_tokens"] - (len(context) - len(row["prompt_token_ids"])), 0)
                    options = dict(sampling, max_tokens=max_tokens, min_tokens=min(floor, max_tokens))
                    return self.generate_one(context, options, watermark=False, seed=seed, stop_at_sentence=stop_at_sentence)
                result = self.algorithm.generate(row["prompt_token_ids"], sample,
                    min_tokens=sampling["min_tokens"], max_tokens=sampling["max_tokens"], seed=seed)
            else:
                result = self.generate_one(row["prompt_token_ids"], sampling, watermark=watermark, seed=seed)
            results.append(result)
        elapsed = time.monotonic() - started
        tokens = sum(len(item["token_ids"]) for item in results)
        self.metadata.update(generation_wall_seconds=elapsed, output_tokens=tokens,
                             tokens_per_second=tokens / elapsed if elapsed > 0 else None)
        return results

    def evidence(self, rows, *, routing_mode=False, entropies=False):
        import torch
        from ..detection import DetectionContext
        contexts = [DetectionContext.from_record(row) for row in rows]
        if self.routing:
            self.routing.enabled = routing_mode
        results = []
        for context in contexts:
            generated = context.generated_ids
            if not generated:
                results.append({"logprobs": [], "token_entropies": []})
                continue
            logits = self._forward(context.input_ids).logits[0, context.prediction_slice].float()
            logp = logits.log_softmax(-1)
            ids = torch.tensor(generated, device=logp.device)
            values = logp.gather(-1, ids.unsqueeze(-1)).squeeze(-1).cpu().tolist()
            probs = logp.exp()
            z = getattr(self.algorithm, "spike_entropy_z", None)
            if entropies and z is None:
                raise ValueError("Algorithm has no spike entropy parameter")
            entropy = (probs / (1 + z * probs)).sum(-1).cpu().tolist() if entropies else None
            results.append({"logprobs": values, "token_entropies": entropy})
        return results

    def hidden(self, ids, *, watermark=False):
        if self.routing:
            self.routing.enabled = watermark
        output = self._forward(ids, hidden=True)
        if output.hidden_states is None:
            raise RuntimeError("Model did not expose hidden_states")
        return [value[0].detach().float().cpu() for value in output.hidden_states]

    def close(self):
        if self.routing:
            self.routing.close()
        if self.draft_routing:
            self.draft_routing.close()
