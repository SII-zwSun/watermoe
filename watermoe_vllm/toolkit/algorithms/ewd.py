# SPDX-License-Identifier: Apache-2.0
# Portions adapted from THU-BPM MarkLLM, Copyright 2024 THU-BPM MarkLLM.
"""Entropy-weighted detection (EWD), using spike entropy rather than Shannon H.

Source: SmartWater-main/watermark/ewd/ewd.py (THU-BPM MarkLLM,
Apache-2.0); https://aclanthology.org/2024.acl-long.630/. Generation biases a keyed
greenlist. Detection weights each hit by S_i - min(S), where
S_i = sum_v p_iv / (1 + z*p_iv). ``token_entropies`` therefore means *spike*
entropies for this method. Prefer ``token_probabilities`` or ``token_logits``
if precomputed evidence is provided; Shannon entropy is not interchangeable.
"""
from math import exp, prod, sqrt
import torch

from .base import DetectionRequirements, DetectionResult
from .kgw import KGWWatermark


class EWDWatermark(KGWWatermark):
    name = "ewd"
    defaults = {**KGWWatermark.defaults, "gamma": 0.5, "delta": 2.0}

    def __init__(self, config=None, **kwargs):
        super().__init__(config, **kwargs)
        if (self.name == "ewd" or self.config.get("ewd")) and (
                self.config["f_scheme"] != "time" or self.config["window_scheme"] != "left"):
            raise ValueError("EWD's ported greenlist uses f_scheme=time and window_scheme=left")

    @property
    def detection_requirements(self):
        return DetectionRequirements(evidence_modes=("clean",), spike_entropies=True)

    @property
    def spike_entropy_z(self):
        gamma = float(self.config["gamma"])
        alpha = exp(float(self.config.get("delta_ewd", self.config["delta"])))
        return (1 - gamma) * (alpha - 1) / (1 - gamma + alpha * gamma)

    def greenlist(self, context, size):
        if len(context) < self.config["prefix_length"]:
            return torch.empty(0, dtype=torch.long, device="cpu")
        previous = prod(context[-self.config["prefix_length"]:]) % size
        rng = torch.Generator(device="cpu").manual_seed(int(self.config["hash_key"]) * previous)
        return torch.randperm(size, generator=rng, device="cpu")[:int(size * self.config["gamma"])]

    def _spike_values(self, prompt_ids, generated_ids, token_entropies=None,
                      token_probabilities=None, token_logits=None):
        if token_logits is not None:
            values = torch.as_tensor(token_logits, dtype=torch.float32)
            if values.ndim != 2:
                raise ValueError("token_logits must have shape [tokens, vocabulary]")
            probabilities = torch.softmax(values, dim=-1)
            values = (probabilities / (1 + self.spike_entropy_z * probabilities)).sum(-1)
        elif token_probabilities is not None:
            probabilities = torch.as_tensor(token_probabilities, dtype=torch.float32)
            if probabilities.ndim != 2 or not bool(torch.isfinite(probabilities).all()) or bool((probabilities < 0).any()):
                raise ValueError("token_probabilities must be finite nonnegative [tokens, vocabulary]")
            if not torch.allclose(probabilities.sum(-1), torch.ones_like(probabilities[:, 0]), atol=1e-3):
                raise ValueError("token_probabilities must sum to one per token")
            values = (probabilities / (1 + self.spike_entropy_z * probabilities)).sum(-1)
        elif token_entropies is not None:
            values = torch.as_tensor(token_entropies, dtype=torch.float64)
            if values.ndim != 1:
                raise ValueError("token_entropies must be a vector of spike entropies")
        elif self.model is not None:
            ids = list(prompt_ids) + list(generated_ids)
            if len(ids) < 2:
                return None
            try:
                model_device = next(self.model.parameters()).device
            except (AttributeError, StopIteration):
                model_device = self.device
            encoded = torch.tensor([ids], dtype=torch.long, device=model_device)
            with torch.no_grad():
                output = self.model(input_ids=encoded, return_dict=True)
                probabilities = torch.softmax(output.logits[0, :-1].float(), dim=-1)
                values = (probabilities / (1 + self.spike_entropy_z * probabilities)).sum(-1)
            # First token has no preceding prediction; it cannot be scored.
            values = torch.cat([values.new_tensor([float("nan")]), values])
        else:
            return None
        values = values.detach().cpu().tolist()
        if len(values) == len(prompt_ids) + len(generated_ids):
            return values[len(prompt_ids):]
        if len(values) != len(generated_ids):
            raise ValueError("Spike entropy evidence must align with generated tokens or full prompt+continuation")
        return values

    def detect(self, prompt_ids, generated_ids, *, text=None, token_entropies=None,
               token_probabilities=None, token_logits=None, **kwargs):
        flags = self._flags(prompt_ids, generated_ids)
        if not flags:
            return self.unavailable("No continuation tokens have sufficient prefix context")
        entropies = self._spike_values(prompt_ids, generated_ids, token_entropies,
                                       token_probabilities, token_logits)
        if entropies is None:
            return self.unavailable("EWD detection requires the detector model or token spike entropies/probabilities")
        selected = [float(entropies[index]) for index, _ in flags]
        if any(not 0 <= value <= 1.00001 for value in selected):
            raise ValueError("EWD expects finite spike entropies in [0,1], not Shannon entropies")
        minimum = min(selected)
        weights = [value - minimum for value in selected]
        gamma = self.config["gamma"]
        denom = sqrt(sum(weight * weight for weight in weights) * gamma * (1 - gamma))
        if denom <= 1e-15:
            return DetectionResult(None, len(flags), {"reason": "Spike entropy weights have zero variation",
                                                     "statistic": "spike_entropy_weighted_z"}, available=False)
        hits = sum(weight * flag for weight, (_, flag) in zip(weights, flags))
        score = (hits - gamma * sum(weights)) / denom
        return DetectionResult(float(score), len(flags), {
            "statistic": "spike_entropy_weighted_z", "spike_entropy_z": self.spike_entropy_z,
            "weighted_green_count": hits, "weight_sum": sum(weights),
            "green_flags": [flag for _, flag in flags], "weights": weights})
