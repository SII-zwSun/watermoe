# SPDX-License-Identifier: Apache-2.0
# Portions adapted from THU-BPM MarkLLM, Copyright 2024 THU-BPM MarkLLM.
"""Exponential/Gumbel-max watermark, with bounded-memory keyed randomness.

The Gumbel-max rule and Gamma-null detector follow SmartWater-main's
watermark/exp_gumbel/exp_gumbel.py (THU-BPM MarkLLM, Apache-2.0), originating
in Aaronson's exponential-sampling watermark. Instead of allocating the upstream
O(prefix_length * vocab_size**2) random table, a context-sum-keyed CPU PRNG
generates each uniform row on demand. This is the same sampling/detection rule
with a different PRF, explicitly included in the fingerprint, not bit parity.
Generation MUST take argmax after this processor (do not sample a second time).
"""
from collections import OrderedDict
import hashlib
import math
import torch

from .base import BaseWatermark, DetectionResult


class EXPGumbelWatermark(BaseWatermark):
    name = "exp_gumbel"
    requires_greedy_sampling = True
    defaults = {"prefix_length": 2, "eps": 1e-20, "temperature": 1.0, "seed": 42,
                "rng_backend": "context_sum_sha256_torch_cpu", "row_cache_size": 16}

    def __init__(self, config=None, **kwargs):
        super().__init__(config, **kwargs)
        if self.config["prefix_length"] < 1 or self.config["temperature"] <= 0:
            raise ValueError("Require prefix_length >= 1 and temperature > 0")
        if not 0 < self.config["eps"] < 0.5 or self.config["row_cache_size"] < 0:
            raise ValueError("Require 0 < eps < 0.5 and row_cache_size >= 0")
        if self.config["rng_backend"] != "context_sum_sha256_torch_cpu":
            raise ValueError("Unsupported EXP Gumbel PRF backend")
        self._rows = OrderedDict()

    def uniform_row(self, context, size):
        context_sum = sum(context[-int(self.config["prefix_length"]):])
        key = (size, context_sum)
        if key in self._rows:
            self._rows.move_to_end(key)
            return self._rows[key]
        material = f"EXPGumbel-v1:{self.config['seed']}:{context_sum}".encode()
        seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "little") % (2**63 - 1)
        rng = torch.Generator(device="cpu").manual_seed(seed)
        row = torch.rand(size, generator=rng, dtype=torch.float64, device="cpu").clamp(
            min=max(float(self.config["eps"]), torch.finfo(torch.float64).eps),
            max=1 - torch.finfo(torch.float64).eps)
        if self.config["row_cache_size"]:
            self._rows[key] = row
            while len(self._rows) > self.config["row_cache_size"]:
                self._rows.popitem(last=False)
        return row

    def apply_logits(self, prompt_ids, generated_ids, logits):
        if logits.ndim != 1:
            raise ValueError("apply_logits expects one [vocab] vector")
        context = list(prompt_ids) + list(generated_ids)
        result = logits.float().clone()
        if len(context) < self.config["prefix_length"]:
            return result
        size = self.vocab_size(logits)
        uniform = self.uniform_row(context, size)
        # Transform in float64 before casting: casting u near 1 to float32 first
        # can round it to 1, producing an infinite Gumbel for large vocabularies.
        gumbel = (-torch.log(-torch.log(uniform))).to(device=logits.device, dtype=torch.float32)
        result[:size] = result[:size] / self.config["temperature"] + gumbel
        return result

    def detect(self, prompt_ids, generated_ids, *, text=None, token_entropies=None, **kwargs):
        size, total, n = self.vocab_size(), 0.0, 0
        for _, context, token in self._positions(prompt_ids, generated_ids, self.config["prefix_length"]):
            if not 0 <= token < size:
                raise ValueError("Detected token is outside watermark vocabulary")
            u = float(self.uniform_row(context, size)[token])
            total += -math.log1p(-u)
            n += 1
        if not n:
            return self.unavailable("No continuation tokens have sufficient prefix context")
        # Sum of independent Exp(1) scores under the null has Gamma(n, 1).
        p_value = float(torch.special.gammaincc(torch.tensor(float(n), dtype=torch.float64, device="cpu"),
                                               torch.tensor(total, dtype=torch.float64, device="cpu")))
        score = -math.log(max(p_value, 1e-300))
        return DetectionResult(score, n, {"statistic": "negative_log_gamma_p", "p_value": p_value,
                              "exponential_sum": total, "null_independence_assumption": True})
