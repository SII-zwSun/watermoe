"""PMark's orthogonal semantic channels and model-sampled median partitions.

Ported from the user's local PMark/utils/{sample,detect,rand}.py.  Sequential
and parallel selection are preserved; no random token greenlist substitutes
for the semantic channel construction. Detector samples come from its own
configured model/precision, not stored generation medians.
"""
from __future__ import annotations

import hashlib
import math
import random

import numpy as np

from .base import DetectionRequirements, DetectionResult
from .semstamp import SemStampWatermark, split_sentences


class PMarkWatermark(SemStampWatermark):
    name = "pmark"
    kind = "semantic"
    defaults = {**SemStampWatermark.defaults, "num_samples": 100, "channels": 1,
                "pivot_seed": 42, "secret_key": 15485863, "parallel": False,
                "median_method": "torch", "soft_count_K": 250., "tolerance": .001,
                "sentence_max_tokens": 128, "detection_seed": 42137}

    def __init__(self, config=None, **kwargs):
        super().__init__(config, **kwargs)
        if int(self.config["channels"]) < 1 or int(self.config["num_samples"]) < 1:
            raise ValueError("PMark channels and num_samples must be positive")
        if self.config["median_method"] not in ("torch", "prior", "hd", "kde"):
            raise ValueError("PMark median_method must be torch/prior/hd/kde")

    @property
    def detection_requirements(self):
        return DetectionRequirements(sentence_sampling=self.config["median_method"] != "prior")

    def _bits(self, sentence_index):
        bits = self.config.get("secret_bits")
        if bits is not None:
            if not bits:
                raise ValueError("PMark secret_bits cannot be empty")
            b = int(self.config["channels"])
            if isinstance(bits[0], list):
                if sentence_index >= len(bits) or len(bits[sentence_index]) != b:
                    raise ValueError("PMark secret_bits does not cover this sentence/channel")
                return [bool(value) for value in bits[sentence_index]]
            start = sentence_index * b
            if start + b > len(bits):
                raise ValueError("PMark secret_bits does not cover this sentence")
            return [bool(value) for value in bits[start:start + b]]
        # Streaming keyed bits avoid a process-working-directory secret file.
        result = []
        for channel in range(int(self.config["channels"])):
            digest = hashlib.sha256(f"{self.config['secret_key']}:{sentence_index}:{channel}".encode()).digest()
            result.append(bool(digest[0] & 1))
        return result

    def _cosines(self, texts):
        embeddings = self._encode(texts)
        channels = int(self.config["channels"])
        if channels > embeddings.shape[1]:
            raise ValueError("PMark channels cannot exceed embedding dimension")
        # Exactly the local PMark get_random_vectors QR construction.
        normals = np.random.default_rng(int(self.config["pivot_seed"])).standard_normal((embeddings.shape[1], channels))
        pivots, _ = np.linalg.qr(normals)
        return (embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)) @ pivots

    def _median(self, values):
        method = self.config["median_method"]
        if method == "prior":
            return 0.
        values = np.asarray(values, dtype=float)
        if method == "torch":
            # torch.median returns lower median for even counts.
            return float(np.sort(values)[(len(values) - 1) // 2])
        if method == "hd":
            from scipy.stats import beta
            n = len(values)
            ordered = np.sort(values)
            edges = np.arange(n + 1) / n
            return float(np.sum(np.diff(beta.cdf(edges, (n + 1) / 2, (n + 1) / 2)) * ordered))
        from scipy.stats import gaussian_kde
        if len(values) < 2 or np.ptp(values) == 0:
            return float(values[0])
        grid = np.linspace(values.min(), values.max(), 10000)
        cdf = np.cumsum(gaussian_kde(values)(grid))
        return float(grid[np.argmin(np.abs(cdf / cdf[-1] - .5))])

    def _candidates(self, context, sample, *, seed, max_tokens, min_tokens=0, allow_terminal=False):
        candidates, terminal = [], []
        for index in range(int(self.config["num_samples"])):
            candidate = sample(context, seed=seed + index, max_tokens=max_tokens, min_tokens=min_tokens, stop_at_sentence=True)
            if candidate["token_ids"] and candidate["text"].strip():
                candidates.append(candidate)
            elif allow_terminal and candidate["token_ids"] and candidate.get("finished"):
                terminal.append(candidate)
        if not candidates:
            if terminal and min_tokens == 0:
                return terminal
            raise RuntimeError("PMark model produced no nonempty candidate sentences")
        return candidates

    def generate(self, prompt_ids, sample, *, min_tokens, max_tokens, seed):
        if self.tokenizer is None:
            raise ValueError("PMark generation requires a tokenizer")
        if not 0 <= min_tokens <= max_tokens:
            raise ValueError("Require 0 <= min_tokens <= max_tokens")
        generated, logs, sentence_index = [], [], 0
        rng = random.Random(seed)
        while len(generated) < max_tokens:
            budget = min(max_tokens - len(generated), int(self.config["sentence_max_tokens"]))
            candidates = self._candidates(list(prompt_ids) + generated, sample,
                seed=seed + sentence_index * int(self.config["num_samples"]),
                max_tokens=budget, min_tokens=min(max(0, min_tokens - len(generated)), budget), allow_terminal=True)
            if not candidates[0]["text"].strip():
                # All candidates ended with EOS after the global minimum.
                chosen = rng.choice(candidates)
                generated.extend(chosen["token_ids"][:max_tokens - len(generated)])
                break
            cosines = self._cosines([c["text"] for c in candidates])
            bits = self._bits(sentence_index)
            if self.config["parallel"]:
                medians = np.array([self._median(cosines[:, j]) for j in range(len(bits))])
                matches = ((cosines >= medians) == np.array(bits)).sum(axis=1)
                alive = np.flatnonzero(matches == matches.max()).tolist()
            else:
                alive, medians = list(range(len(candidates))), []
                for j, bit in enumerate(bits):
                    median = self._median(cosines[alive, j])
                    medians.append(median)
                    kept = [i for i in alive if (cosines[i, j] >= median if bit else cosines[i, j] < median)]
                    if not kept:
                        kept = [i for i in alive if (cosines[i, j] > median if bit else cosines[i, j] <= median)]
                    alive = kept or [rng.choice(alive)]
            chosen = candidates[rng.choice(alive)]
            logs.append({"sentence_index": sentence_index, "candidates": len(candidates), "survivors": len(alive), "step_medians": list(medians)})
            generated.extend(chosen["token_ids"][:max_tokens - len(generated)])
            sentence_index += 1
            if chosen.get("finished", False) and len(generated) >= min_tokens:
                break
        return {"token_ids": generated, "text": self.tokenizer.decode(generated, skip_special_tokens=True),
                "metadata": {"sentences": logs, "minimum_satisfied": len(generated) >= min_tokens}}

    def detect(self, prompt_ids, generated_ids, *, text=None, sample=None, **kwargs):
        if self.tokenizer is None:
            raise ValueError("PMark detection requires the generation-compatible tokenizer")
        if self.config["median_method"] != "prior" and sample is None:
            return DetectionResult(None, 0, {"reason": "PMark needs a detector-model sentence sampling callback to estimate contextual channel medians"}, available=False)
        text = text if text is not None else self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        sentences = split_sentences(text, self.config["sentence_splitter"])
        context, greens, logs = list(prompt_ids), [], []
        for index, sentence in enumerate(sentences):
            bits = self._bits(index)
            if self.config["median_method"] == "prior":
                medians = np.zeros(len(bits))
            else:
                try:
                    candidates = self._candidates(context, sample,
                        seed=int(self.config["detection_seed"]) + index * int(self.config["num_samples"]),
                        max_tokens=int(self.config["sentence_max_tokens"]))
                except RuntimeError as exc:
                    return DetectionResult(None, 0, {"reason": str(exc), "sentence_index": index}, available=False)
                sample_cosines = self._cosines([c["text"] for c in candidates])
                medians = np.array([self._median(sample_cosines[:, j]) for j in range(len(bits))])
            cosine = self._cosines([sentence])[0]
            signal = []
            for c, median, bit in zip(cosine, medians, bits):
                match = c >= median - self.config["tolerance"] if bit else c <= median + self.config["tolerance"]
                K = self.config["soft_count_K"]
                signal.append(1. if match else (math.exp(-float(K) * abs(c - median)) if K is not None else 0.))
            greens.extend(signal)
            logs.append({"sentence_index": index, "channel_signals": signal, "medians": medians.tolist()})
            context.extend(self.tokenizer.encode(sentence, add_special_tokens=False))
        n = len(greens)
        return DetectionResult((sum(greens) - .5 * n) / math.sqrt(.25 * n) if n else None, n,
            {"channel_signals": greens, "sentences": logs, "null_probability": .5}, available=bool(n))
