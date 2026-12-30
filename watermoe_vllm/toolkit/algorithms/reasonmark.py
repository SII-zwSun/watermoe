# SPDX-License-Identifier: Apache-2.0
# Adapted from the Apache-2.0 Lix0101/ReasonMark implementation.
"""ReasonMark: clean reasoning, criticality-weighted PSV, adaptive answer bias.

Adapted from Lix0101/ReasonMark (Apache-2.0), watermark/ours/ours.py.
Global causal contribution, competitive persistence, weighted principal
component extraction, and online semantic-vector updates follow that source.
CPU keyed permutations and deterministic SVD replace device RNG/pca_lowrank;
these choices are explicitly fingerprinted. Detector scores answer tokens only.
"""
from __future__ import annotations

import math
import string
from collections import OrderedDict

import torch
import torch.nn.functional as F

from .base import BaseWatermark, DetectionResult


class ReasonMarkWatermark(BaseWatermark):
    name = "reasonmark"
    kind = "token"
    defaults = {"gamma": .5, "hash_key": 15485863, "prefix_length": 1,
                "f_scheme": "time", "window_scheme": "left", "delta0": 1.5,
                "delta_lambda": 3., "beta0": .1, "top_k_candidates": 10,
                "critical_tokens": 10, "think_end": "</think>",
                "rng_backend": "torch_cpu", "psv_solver": "deterministic_svd",
                "trace_cache_requests": 2, "filter_pos": True,
                "pos_filter_backend": "manual"}

    def __init__(self, config=None, **kwargs):
        super().__init__(config, **kwargs)
        if not 0 < self.config["gamma"] < 1 or int(self.config["prefix_length"]) < 1:
            raise ValueError("ReasonMark requires gamma in (0,1) and prefix_length >= 1")
        if self.config["f_scheme"] not in ("time", "additive", "skip", "min") or self.config["window_scheme"] not in ("left", "self"):
            raise ValueError("Invalid ReasonMark hash/window scheme")
        if self.config["rng_backend"] != "torch_cpu" or self.config["psv_solver"] != "deterministic_svd":
            raise ValueError("Unsupported ReasonMark RNG/PSV solver")
        if int(self.config["top_k_candidates"]) < 2 or int(self.config["critical_tokens"]) < 1:
            raise ValueError("ReasonMark needs >=2 competing candidates and >=1 critical token")
        if self.config["pos_filter_backend"] not in ("manual", "spacy"):
            raise ValueError("ReasonMark pos_filter_backend must be manual or spacy")
        self._prfs, self._traces = {}, OrderedDict()
        self._embedding_weight = None
        self._nlp = None

    def _end_ids(self):
        if "think_end_ids" in self.config:
            return list(self.config["think_end_ids"])
        if self.tokenizer is None:
            raise ValueError("ReasonMark needs tokenizer or explicit think_end_ids")
        return self.tokenizer.encode(self.config["think_end"], add_special_tokens=False)

    def _answer_start(self, generated):
        marker = self._end_ids()
        if not marker:
            raise ValueError("ReasonMark think_end must tokenize to a nonempty sequence")
        for i in range(len(generated) - len(marker) + 1):
            if list(generated[i:i + len(marker)]) == marker:
                return i + len(marker), i
        return None, None

    def green_ids(self, context, size):
        if len(context) < int(self.config["prefix_length"]):
            return torch.empty(0, dtype=torch.long, device="cpu")
        if size not in self._prfs:
            generator = torch.Generator(device="cpu").manual_seed(int(self.config["hash_key"]))
            self._prfs[size] = torch.randperm(size, generator=generator, device="cpu")
        prf = self._prfs[size]
        window = context[-int(self.config["prefix_length"]):]
        scheme = self.config["f_scheme"]
        if scheme == "time":
            h = math.prod(int(t) for t in window)
            f = int(prf[h % size])
        elif scheme == "additive":
            f = int(prf[sum(int(t) for t in window) % size])
        elif scheme == "skip":
            f = int(prf[int(window[0])])
        else:
            f = min(int(prf[int(t)]) for t in window)
        count = int(size * self.config["gamma"])
        generator = torch.Generator(device="cpu")
        if self.config["window_scheme"] == "left":
            generator.manual_seed((int(self.config["hash_key"]) * f) % size)
            return torch.randperm(size, generator=generator, device="cpu")[:count]
        result = []
        for candidate in range(size):
            generator.manual_seed((f * int(prf[candidate])) % size)
            if candidate in torch.randperm(size, generator=generator, device="cpu")[:count]:
                result.append(candidate)
        return torch.tensor(result, dtype=torch.long, device="cpu")

    def _embeddings(self):
        if self._embedding_weight is None:
            if self.model is not None:
                self._embedding_weight = self.model.get_input_embeddings().weight.detach()
            elif self.config.get("embedding_path"):
                data = torch.load(self.config["embedding_path"], map_location="cpu", weights_only=True)
                self._embedding_weight = data["weight"] if isinstance(data, dict) else data
            else:
                raise RuntimeError("ReasonMark needs the model input embeddings: use HF backend or export get_input_embeddings().weight to embedding_path for vLLM")
            if self._embedding_weight.ndim != 2 or not bool(torch.isfinite(self._embedding_weight).all()):
                raise ValueError("ReasonMark embedding asset must be a finite [vocabulary, hidden] tensor")
        return self._embedding_weight

    def criticality_scores(self, tokens, logits):
        """CS = GCC * log(1 + CPS), with upstream probability-space formulas."""
        logits = logits.float()
        tokens = torch.as_tensor(tokens, dtype=torch.long, device=logits.device)
        probabilities = logits.softmax(-1)
        n, size = probabilities.shape
        transition_kl = probabilities.new_zeros(n)
        if n > 1:
            transition_kl[1:] = (probabilities[1:] * ((probabilities[1:] + 1e-10).log() - (probabilities[:-1] + 1e-10).log())).sum(-1)
        normalized = F.normalize(probabilities, dim=-1, eps=1e-10)
        future_similarity = (normalized @ normalized.T).triu(diagonal=1)
        alpha = future_similarity / (future_similarity.sum(-1, keepdim=True) + 1e-10)
        B = transition_kl[:, None] * alpha
        gcc = probabilities.new_zeros(size)
        # Vocabulary chunks avoid another full N x V temporary.
        for start in range(0, size, 4096):
            chunk = probabilities[:, start:start + 4096]
            gcc[start:start + 4096] = (chunk * (B @ chunk)).sum(0)
        top = logits.topk(min(int(self.config["top_k_candidates"]), size), dim=-1).indices
        future_counts = probabilities.new_zeros(size)
        cps = probabilities.new_zeros(size)
        for i in range(n - 1, -1, -1):
            selected = int(tokens[i])
            inverse_surprise = 1 / (-probabilities[i, selected].clamp_min(1e-12).log()).clamp_min(1e-6)
            top_two = probabilities[i].topk(2).values
            cps[selected] += inverse_surprise * (1 - (top_two[0] - top_two[1]).abs()) * future_counts[selected]
            others = top[i][top[i] != selected]
            cps[others] += inverse_surprise * (1 - (probabilities[i, others] - probabilities[i, selected]).abs().clamp(max=1)) * future_counts[others]
            future_counts[top[i]] += 1
        return gcc * torch.log1p(cps)

    def _excluded(self, token):
        if self.tokenizer is None or not self.config["filter_pos"]:
            return False
        text = self.tokenizer.decode([int(token)], skip_special_tokens=True).strip()
        stopwords = {"the", "and", "a", "an", "to", "of", "in", "on", "for", "with", "as", "at", "by", "from", "or", "but", "if", "is", "are", "be", "was", "were", "this", "that", "these", "those", "it", "i", "no", "he", "she", "they", "we", "you", "my", "your", "their", "our", "its"}
        if not text or text.lower() in stopwords or all(char in string.punctuation for char in text):
            return True
        if self.config["pos_filter_backend"] == "manual":
            return False
        if self._nlp is None:
            try:
                import spacy
                self._nlp = spacy.load("en_core_web_sm")
            except (ImportError, OSError) as exc:
                raise RuntimeError("ReasonMark pos_filter_backend='spacy' requires locally installed spaCy and en_core_web_sm; choose 'manual' for the deterministic built-in filter") from exc
        if self._nlp is not None:
            document = self._nlp(text)
            return len(document) == 1 and document[0].pos_ in {"ADP", "CCONJ", "SCONJ", "DET", "AUX", "PUNCT", "PART"}
        return False

    def principal_semantic_vector(self, tokens, logits):
        scores = self.criticality_scores(tokens, logits)
        ordered = scores.argsort(descending=True).tolist()
        chosen = [token for token in ordered if not self._excluded(token)][:int(self.config["critical_tokens"])]
        if not chosen:
            chosen = ordered[:1]
        embeddings = self._embeddings()
        E = F.normalize(embeddings[torch.tensor(chosen, device=embeddings.device)].float(), dim=-1)
        weights = scores[chosen].softmax(-1).to(E.device)
        mean = (weights[:, None] * E).sum(0)
        centered = (E - mean) * weights.sqrt()[:, None]
        if centered.shape[0] >= 2 and bool(centered.abs().max() > 1e-12):
            _, _, vectors = torch.linalg.svd(centered, full_matrices=False)
            vector = vectors[0]
            # Principal axes are sign-ambiguous; make the direction reproducible.
            alignment = torch.dot(vector, mean)
            sign = alignment if abs(float(alignment)) > 1e-10 else vector[vector.abs().argmax()]
            vector = vector * (1 if float(sign) >= 0 else -1)
        else:
            vector = mean
        return F.normalize(vector, dim=0)

    def _trace(self, prompt):
        key = tuple(int(t) for t in prompt)
        if key not in self._traces:
            self._traces[key] = {"logits": {}, "psv": {}}
        self._traces.move_to_end(key)
        while len(self._traces) > int(self.config["trace_cache_requests"]):
            self._traces.popitem(last=False)
        return self._traces[key]

    def _thinking_logits(self, prompt_ids, thinking, trace):
        prefixes = [tuple(thinking[:i]) for i in range(len(thinking))]
        if all(prefix in trace["logits"] for prefix in prefixes):
            return torch.stack([trace["logits"][prefix] for prefix in prefixes])
        if self.model is None:
            raise RuntimeError("ReasonMark thinking trace was evicted or unavailable; increase trace_cache_requests or use HF backend for teacher-forced reconstruction")
        device = self.model.get_input_embeddings().weight.device
        ids = torch.tensor([list(prompt_ids) + list(thinking)], device=device)
        with torch.inference_mode():
            output = self.model(ids, use_cache=False).logits[0]
        start = len(prompt_ids) - 1
        if start < 0:
            raise ValueError("ReasonMark needs a nonempty prompt for causal trace reconstruction")
        return output[start:start + len(thinking)].float().cpu()

    def apply_logits(self, prompt_ids, generated_ids, logits):
        generated = [int(t) for t in generated_ids]
        answer_start, think_end = self._answer_start(generated)
        trace = self._trace(prompt_ids)
        if answer_start is None:
            trace["logits"][tuple(generated)] = logits.detach().float().cpu().clone()
            return logits.clone()
        if think_end == 0:
            raise RuntimeError("ReasonMark requires a nonempty thinking phase before </think>; a generic KGW fallback would change the algorithm")
        key = tuple(generated[:answer_start])
        if key not in trace["psv"]:
            thinking = generated[:think_end]
            thinking_logits = self._thinking_logits(prompt_ids, thinking, trace)
            trace["psv"][key] = self.principal_semantic_vector(thinking, thinking_logits)
            # Free the N x V trace after extracting its principal vector.
            trace["logits"].clear()
        R = trace["psv"][key].clone()
        embeddings = self._embeddings()
        # Reconstruct answer updates from complete IDs, safe under rollback.
        for token in generated[answer_start:]:
            embedding = F.normalize(embeddings[token].float(), dim=0)
            beta = float(self.config["beta0"]) * torch.dot(embedding, R).clamp(0., 1.)
            R = F.normalize((1 - beta) * R + beta * embedding, dim=0)
        context = list(prompt_ids) + generated
        green = self.green_ids(context, self.vocab_size(logits))
        E = F.normalize(embeddings[green.to(embeddings.device)].float(), dim=-1)
        strength = float(self.config["delta0"]) + float(self.config["delta_lambda"]) * (E @ R).clamp(0., 1.)
        result = logits.clone()
        result[green.to(logits.device)] += strength.to(device=logits.device, dtype=logits.dtype)
        return result

    def detect(self, prompt_ids, generated_ids, *, text=None, **kwargs):
        generated = [int(t) for t in generated_ids]
        answer_start, _ = self._answer_start(generated)
        if answer_start is None:
            return self.unavailable("No complete </think> marker: ReasonMark never watermarks the thinking phase")
        size, flags = self.vocab_size(), []
        for index in range(answer_start, len(generated)):
            context = list(prompt_ids) + generated[:index]
            if len(context) >= int(self.config["prefix_length"]):
                flags.append(generated[index] in self.green_ids(context, size))
        n, gamma = len(flags), float(self.config["gamma"])
        if not n:
            return self.unavailable("No answer tokens after </think>")
        return DetectionResult((sum(flags) - n * gamma) / math.sqrt(n * gamma * (1 - gamma)), n,
                               {"green_tokens": sum(flags), "answer_start": answer_start, "thinking_tokens_scored": 0})
