# SPDX-License-Identifier: Apache-2.0
# Portions adapted from THU-BPM MarkLLM, Copyright 2024 THU-BPM MarkLLM.
"""SynthID-Text multilayer tournament sampling and mean detectors.

Adapted from SmartWater-main/watermark/synthid/synthid.py and detector.py
(THU-BPM MarkLLM, Apache-2.0), based on Google DeepMind's SynthID-Text
implementation. Uses its int64 LCG hash, keyed Bernoulli table, sequential
probability tournament, and bounded repeated-context mask. Request history is
reconstructed from token IDs so batch interleaving and speculative rollback do
not leak state. Actual prompt context replaces upstream zero-initialized context.
Mean and weighted-mean detectors are supported; learned Bayesian detection
requires a separately trained detector and is explicitly rejected here.
"""
from collections import deque
import torch

from .base import BaseWatermark, DetectionResult


_MULTIPLIER = 6364136223846793005
_MASK64 = (1 << 64) - 1


def _signed(value):
    value &= _MASK64
    return value - (1 << 64) if value >= 1 << 63 else value


class SynthIDWatermark(BaseWatermark):
    name = "synthid"
    sampling_temperature_in_processor = True
    defaults = {"ngram_len": 5, "keys": [654, 400, 836, 123, 340, 443, 597, 160, 57, 29,
                590, 639, 13, 715, 468, 990, 966, 226, 324, 585, 118, 504, 421, 521,
                129, 669, 732, 225, 90, 960], "sampling_table_size": 65536,
                "sampling_table_seed": 0, "context_history_size": 1024,
                "watermark_mode": "non-distortionary", "num_leaves": 2,
                "detector_type": "mean", "temperature": 1.0, "rng_backend": "torch_cpu"}

    def __init__(self, config=None, **kwargs):
        super().__init__(config, **kwargs)
        if self.config["ngram_len"] < 2 or not self.config["keys"]:
            raise ValueError("SynthID requires ngram_len >= 2 and nonempty keys")
        if self.config["sampling_table_size"] < 2 or self.config["context_history_size"] < 1:
            raise ValueError("Invalid sampling table/history size")
        if self.config["watermark_mode"] not in ("non-distortionary", "distortionary"):
            raise ValueError("SynthID mode must be non-distortionary or distortionary")
        if self.config["num_leaves"] < 2 or self.config["temperature"] <= 0:
            raise ValueError("SynthID requires num_leaves >= 2 and temperature > 0")
        if self.config["detector_type"] not in ("mean", "weighted_mean"):
            raise ValueError("SynthID supports mean/weighted_mean; Bayesian detection needs a separately trained checkpoint")
        if self.config["rng_backend"] != "torch_cpu":
            raise ValueError("Only deployment-independent torch_cpu table RNG is supported")
        self._tables = {}

    @property
    def prefix_length(self):
        return int(self.config["ngram_len"]) - 1

    def _table(self, device):
        key = str(device)
        if key not in self._tables:
            rng = torch.Generator(device="cpu").manual_seed(int(self.config["sampling_table_seed"]))
            self._tables[key] = torch.randint(0, 2, (int(self.config["sampling_table_size"]),),
                                             generator=rng, dtype=torch.long, device="cpu").to(device)
        return self._tables[key]

    def context_hash(self, context):
        result = 1
        for token in context[-self.prefix_length:]:
            result = _signed((result + int(token)) * _MULTIPLIER + 1)
        return result

    def g_values(self, context, candidates):
        """Return [candidates, depth] g-values using signed-int64 overflow."""
        hash_context = self.context_hash(context)
        candidate_hashes = (candidates.to(torch.int64) + hash_context) * _MULTIPLIER + 1
        keys = torch.tensor(self.config["keys"], dtype=torch.int64, device=candidates.device)
        keyed = (candidate_hashes[:, None] + keys[None, :]) * _MULTIPLIER + 1
        return self._table(candidates.device)[keyed.remainder(self.config["sampling_table_size"])].float()

    def _history(self, prompt_ids, generated_ids):
        history = deque(maxlen=int(self.config["context_history_size"]))
        for _, context, _ in self._positions(prompt_ids, generated_ids, self.prefix_length):
            history.append(self.context_hash(context))
        return history

    def apply_logits(self, prompt_ids, generated_ids, logits):
        if logits.ndim != 1:
            raise ValueError("apply_logits expects one [vocab] vector")
        context = list(prompt_ids) + list(generated_ids)
        scores = logits.float() / self.config["temperature"]
        if len(context) < self.prefix_length:
            return scores.clone()
        if self.config["watermark_mode"] == "non-distortionary":
            if self.context_hash(context) in self._history(prompt_ids, generated_ids):
                return scores.clone()
        # The model can have padded vocabulary entries. Their probabilities are
        # retained; the complete logit vocabulary is hashed without tokenization.
        candidates = torch.arange(logits.shape[-1], device=logits.device)
        g_values = self.g_values(context, candidates)
        probabilities = torch.softmax(scores, dim=-1)
        if not bool(torch.isfinite(probabilities).all()):
            raise ValueError("SynthID logits have no finite probability distribution")
        for depth in range(len(self.config["keys"])):
            g = g_values[:, depth]
            mass = (g * probabilities).sum()
            if self.config["watermark_mode"] == "non-distortionary":
                probabilities = probabilities * (1 + g - mass)
            else:
                leaves = self.config["num_leaves"]
                red_factor = (1 - mass).pow(leaves - 1)
                green_factor = (1 - (1 - mass).pow(leaves)) / mass.clamp_min(torch.finfo(probabilities.dtype).tiny)
                probabilities = probabilities * torch.where(g.bool(), green_factor, red_factor)
        return probabilities.log()

    def detect(self, prompt_ids, generated_ids, *, text=None, token_entropies=None, **kwargs):
        history = deque(maxlen=int(self.config["context_history_size"]))
        rows, ignored = [], 0
        eos = self.config.get("eos_token_id", getattr(self.tokenizer, "eos_token_id", None))
        eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) if eos is not None else set()
        # Detection and generation traverse the same continuation contexts. Prompt
        # ngrams do not enter the repeated-context history because they were clean.
        for _, context, token in self._positions(prompt_ids, generated_ids, self.prefix_length):
            if token in eos_ids:
                break
            hashed = self.context_hash(context)
            repeated = hashed in history
            history.append(hashed)
            if repeated and self.config["watermark_mode"] == "non-distortionary":
                ignored += 1
                continue
            candidates = torch.tensor([token], dtype=torch.long, device="cpu")
            rows.append(self.g_values(context, candidates)[0])
        if not rows:
            return self.unavailable("No unmasked SynthID continuation ngrams", repeated_contexts=ignored)
        values = torch.stack(rows)
        if self.config["detector_type"] == "weighted_mean":
            weights = torch.tensor(self.config.get("detector_weights", torch.linspace(10, 1, values.shape[-1]).tolist()),
                                   dtype=torch.float32, device="cpu")
            if weights.shape != (values.shape[-1],) or bool((weights < 0).any()) or not bool(torch.isfinite(weights).all()) or weights.sum() <= 0:
                raise ValueError("SynthID detector_weights must be finite, nonnegative, and match watermark depth")
            score = float((values * weights).sum() / (len(rows) * weights.sum()))
        else:
            score = float(values.mean())
        return DetectionResult(score, len(rows), {"statistic": self.config["detector_type"] + "_g_value",
                               "depth": values.shape[-1], "repeated_contexts": ignored,
                               "g_values": values.tolist()})
