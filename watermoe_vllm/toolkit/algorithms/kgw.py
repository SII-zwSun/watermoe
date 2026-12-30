# SPDX-License-Identifier: Apache-2.0
# Portions adapted from THU-BPM MarkLLM, Copyright 2024 THU-BPM MarkLLM.
"""Kirchenbauer et al. greenlist watermark (KGW).

Reference: https://arxiv.org/abs/2301.10226. Hash/greenlist formulas follow
SmartWater-main/watermark/kgw/kgw.py (THU-BPM MarkLLM, Apache-2.0).
CPU PyTorch generators deliberately keep keys stable across GPU deployments;
CUDA MarkLLM RNG bit parity is not claimed. Both leftHash and selfHash are exposed.
"""
from math import prod, sqrt
from collections import OrderedDict
import torch

from .base import BaseWatermark, DetectionResult


class KGWWatermark(BaseWatermark):
    name = "kgw"
    defaults = {"gamma": 0.6, "delta": 2.0, "hash_key": 15485863,
                "prefix_length": 1, "f_scheme": "time", "window_scheme": "left",
                "rng_backend": "torch_cpu"}

    def __init__(self, config=None, **kwargs):
        super().__init__(config, **kwargs)
        if not 0 < self.config["gamma"] < 1:
            raise ValueError("gamma must be between 0 and 1")
        if not isinstance(self.config["prefix_length"], int) or self.config["prefix_length"] < 1:
            raise ValueError("prefix_length must be a positive integer")
        if self.config["f_scheme"] not in ("time", "additive", "skip", "min"):
            raise ValueError("f_scheme must be time/additive/skip/min")
        if self.config["window_scheme"] not in ("left", "self"):
            raise ValueError("window_scheme must be left/self")
        if self.config["rng_backend"] != "torch_cpu":
            raise ValueError("Only deployment-independent torch_cpu RNG is supported")
        self._prfs = {}
        self._green_masks = OrderedDict()

    def _prf(self, size):
        if size not in self._prfs:
            rng = torch.Generator(device="cpu").manual_seed(int(self.config["hash_key"]))
            self._prfs[size] = torch.randperm(size, generator=rng, device="cpu")
        return self._prfs[size]

    def _f(self, context, size):
        prefix = context[-self.config["prefix_length"]:]
        prf = self._prf(size)
        scheme = self.config["f_scheme"]
        if scheme == "time":
            return int(prf[prod(prefix) % size])
        if scheme == "additive":
            return int(prf[sum(prefix) % size])
        if scheme == "skip":
            return int(prf[prefix[0]])
        return min(int(prf[token]) for token in prefix)

    def greenlist(self, context, size):
        if len(context) < self.config["prefix_length"]:
            return torch.empty(0, dtype=torch.long, device="cpu")
        count = int(size * self.config["gamma"])
        f_value = self._f(context, size)
        if self.config["window_scheme"] == "left":
            seed = (int(self.config["hash_key"]) * f_value) % size
            rng = torch.Generator(device="cpu").manual_seed(seed)
            return torch.randperm(size, generator=rng, device="cpu")[:count]
        # selfHash candidates include themselves in their own membership test.
        result = []
        for token, prf_value in enumerate(self._prf(size)):
            rng = torch.Generator(device="cpu").manual_seed((f_value * int(prf_value)) % size)
            if bool((torch.randperm(size, generator=rng, device="cpu")[:count] == token).any()):
                result.append(token)
        return torch.tensor(result, dtype=torch.long, device="cpu")

    def apply_logits(self, prompt_ids, generated_ids, logits):
        if logits.ndim != 1:
            raise ValueError("apply_logits expects one [vocab] vector")
        context = list(prompt_ids) + list(generated_ids)
        result = logits.clone()
        if len(context) >= self.config["prefix_length"]:
            green = self.greenlist(context, self.vocab_size(logits)).to(logits.device)
            result[green] += self.config["delta"]
        return result

    def _flags(self, prompt_ids, generated_ids):
        size = self.vocab_size()
        identity = self.fingerprint
        # Long saved continuations repeat the same prefix frequently. Reuse
        # membership masks instead of allocating/scanning a vocab permutation
        # at every token. Bound this CPU-only detection cache to 64 MiB.
        cache_limit = max(1, min(1024, 64 * 1024**2 // size))
        rows = []
        for index, context, token in self._positions(prompt_ids, generated_ids, self.config["prefix_length"]):
            if not 0 <= token < size:
                raise ValueError(f"Token {token} is outside watermark vocabulary {size}")
            key = (identity, size, tuple(context[-self.config["prefix_length"]:]))
            mask = self._green_masks.pop(key, None)
            if mask is None:
                mask = torch.zeros(size, dtype=torch.bool, device="cpu")
                mask[self.greenlist(context, size)] = True
            self._green_masks[key] = mask
            while len(self._green_masks) > cache_limit:
                self._green_masks.popitem(last=False)
            rows.append((index, int(mask[token])))
        return rows

    def detect(self, prompt_ids, generated_ids, *, text=None, token_entropies=None, **kwargs):
        flags = self._flags(prompt_ids, generated_ids)
        count, n = sum(flag for _, flag in flags), len(flags)
        if not n:
            return self.unavailable("No continuation tokens have sufficient prefix context")
        gamma = self.config["gamma"]
        z = (count - gamma * n) / sqrt(n * gamma * (1 - gamma))
        return DetectionResult(float(z), n, {"green_count": count, "green_fraction": count / n,
                               "green_flags": [flag for _, flag in flags], "statistic": "green_z"})
