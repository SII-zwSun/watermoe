# SPDX-License-Identifier: Apache-2.0
# Portions adapted from THU-BPM MarkLLM, Copyright 2024 THU-BPM MarkLLM.
"""SemStamp sentence rejection sampling with random-projection semantic hashes.

Port of SmartWater/MarkLLM's Apache-2.0 SemStamp implementation.  Model
sampling is supplied by the runner, so the same semantic filter works with
HF and vLLM.  The embedder and projection seed are part of the watermark key.
"""
from __future__ import annotations

import math
import re
from typing import Sequence

import numpy as np
import torch

from .base import BaseWatermark, DetectionResult


def split_sentences(text: str, backend="regex") -> list[str]:
    """Explicit segmentation choice; ambient NLTK availability never changes it.

    The default deterministic punctuation splitter is a portability change from
    upstream Punkt. Set sentence_splitter='nltk' to reproduce that dependency.
    """
    if backend == "regex":
        return [s.strip() for s in re.split(r"(?<=[.!?。！？])\s+|(?<=[。！？])", text) if s.strip()]
    if backend != "nltk":
        raise ValueError("sentence_splitter must be regex or nltk")
    from ...dependencies import enable_vendor
    enable_vendor()
    try:
        from nltk.tokenize import sent_tokenize
        return [s for s in sent_tokenize(text) if s.strip()]
    except (ImportError, LookupError) as exc:
        raise RuntimeError("Explicit NLTK sentence splitter requires local Punkt data; install project vendor resources or set sentence_splitter='regex'") from exc


class SemStampWatermark(BaseWatermark):
    name = "semstamp"
    kind = "semantic"
    defaults = {"gamma": .25, "dimension_d": 3, "margin_m": .05,
                "prime_P": 15485863, "projection_seed": 1234, "N_max": 100,
                "embedder": "sentence-transformers/all-mpnet-base-v1", "sentence_splitter": "regex"}

    def __init__(self, config=None, **kwargs):
        super().__init__(config, **kwargs)
        self.config = {**self.defaults, **self.config}
        if not 0 < self.config["gamma"] < 1:
            raise ValueError("SemStamp gamma must be between zero and one")
        if not 1 <= int(self.config["dimension_d"]) <= 20:
            raise ValueError("SemStamp dimension_d must be in [1,20]")
        if int(2 ** int(self.config["dimension_d"]) * self.config["gamma"]) == 0:
            raise ValueError("SemStamp gamma selects no hash bins; increase gamma or dimension_d")
        if not 0 <= float(self.config["margin_m"]) < 1 or int(self.config["N_max"]) < 1:
            raise ValueError("SemStamp requires margin_m in [0,1) and N_max >= 1")
        if self.config["sentence_splitter"] not in ("regex", "nltk"):
            raise ValueError("sentence_splitter must be regex or nltk")
        self._embedder = None
        self._normals = None

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        if self._embedder is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError("SemStamp/PMark require sentence-transformers; install the toolkit extra") from exc
            self._embedder = SentenceTransformer(self.config.get("path_to_embedder", self.config["embedder"]),
                                                device=str(self.device), local_files_only=True)
        values = self._embedder.encode(list(texts), convert_to_numpy=True)
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or not np.isfinite(values).all():
            raise ValueError("Sentence embedder must return finite [sentences, dimension] embeddings")
        return values

    def _hashes(self, texts):
        embeddings = self._encode(texts)
        if self._normals is None or self._normals.shape[1] != embeddings.shape[1]:
            # Matches nearpy RandomBinaryProjections.reset: RandomState.randn.
            self._normals = np.random.RandomState(int(self.config["projection_seed"])).randn(
                int(self.config["dimension_d"]), embeddings.shape[1])
        projection = embeddings @ self._normals.T
        bits = projection > 0
        weights = 2 ** np.arange(bits.shape[1] - 1, -1, -1)
        hashes = bits.astype(np.int64) @ weights
        denom = np.linalg.norm(embeddings, axis=1)[:, None] * np.linalg.norm(self._normals, axis=1)[None, :]
        margins = np.min(np.abs(projection) / np.maximum(denom, 1e-12), axis=1)
        return hashes.tolist(), margins.tolist()

    def _green(self, previous_hash):
        n_bins = 2 ** int(self.config["dimension_d"])
        generator = torch.Generator(device="cpu").manual_seed(int(self.config["prime_P"]) * int(previous_hash))
        return set(torch.randperm(n_bins, generator=generator, device="cpu")[:int(n_bins * self.config["gamma"])].tolist())

    def apply_logits(self, prompt_ids, generated_ids, logits):
        raise RuntimeError("SemStamp uses sentence rejection sampling; call generate with a sentence sampling callback")

    def generate(self, prompt_ids, sample, *, min_tokens, max_tokens, seed):
        if self.tokenizer is None:
            raise ValueError("Semantic generation requires a tokenizer")
        if not 0 <= min_tokens <= max_tokens:
            raise ValueError("Require 0 <= min_tokens <= max_tokens")
        prompt = self.tokenizer.decode(prompt_ids, skip_special_tokens=True)
        previous_hash = self._hashes([prompt])[0][0]
        generated, trials, fallbacks = [], 0, 0
        while len(generated) < max_tokens:
            green = self._green(previous_hash)
            candidate = None
            for attempt in range(int(self.config["N_max"])):
                candidate = sample(list(prompt_ids) + generated, seed=seed + trials,
                                   max_tokens=max_tokens - len(generated),
                                   min_tokens=max(0, min_tokens - len(generated)), stop_at_sentence=True)
                trials += 1
                if not candidate["token_ids"]:
                    break
                hashes, margins = self._hashes([candidate["text"]])
                if hashes[0] in green and margins[0] >= float(self.config["margin_m"]):
                    break
            else:
                # Fix upstream's unbounded rejection bug: fallback is explicit.
                fallbacks += 1
            if candidate is None or not candidate["token_ids"]:
                break
            generated.extend(candidate["token_ids"][:max_tokens - len(generated)])
            previous_hash = self._hashes([candidate["text"]])[0][0]
            if candidate.get("finished", False) and len(generated) >= min_tokens:
                break
        return {"token_ids": generated, "text": self.tokenizer.decode(generated, skip_special_tokens=True),
                "metadata": {"sentence_trials": trials, "fallback_sentences": fallbacks,
                             "minimum_satisfied": len(generated) >= min_tokens}}

    def detect(self, prompt_ids, generated_ids, *, text=None, **kwargs):
        if text is None:
            if self.tokenizer is None:
                raise ValueError("SemStamp detection requires text or tokenizer")
            text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        sentences = split_sentences(text, self.config["sentence_splitter"])
        prompt = self.tokenizer.decode(prompt_ids, skip_special_tokens=True) if self.tokenizer is not None and len(prompt_ids) else None
        if prompt:
            contexts = [prompt] + sentences
        else:
            contexts = sentences
        if len(contexts) < 2:
            return DetectionResult(None, 0, {"reason": "Need an initial context and at least one subsequent sentence"}, available=False)
        hashes, _ = self._hashes(contexts)
        flags = [current in self._green(previous) for previous, current in zip(hashes, hashes[1:])]
        # Integer hash-bin selection may make effective gamma differ slightly.
        n_bins = 2 ** int(self.config["dimension_d"])
        gamma = int(n_bins * self.config["gamma"]) / n_bins
        if gamma == 0:
            raise ValueError("SemStamp gamma selects no hash bins; increase gamma or dimension_d")
        n = len(flags)
        score = (sum(flags) - n * gamma) / math.sqrt(n * gamma * (1 - gamma))
        return DetectionResult(score, n, {"green_sentences": sum(flags), "sentence_flags": flags, "effective_gamma": gamma})
