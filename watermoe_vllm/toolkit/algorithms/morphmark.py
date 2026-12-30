# SPDX-License-Identifier: Apache-2.0
# Portions adapted from THU-BPM MarkLLM, Copyright 2024 THU-BPM MarkLLM.
"""MorphMark's probability-mass transport, preserving relative within-list odds.

Source: SmartWater-main/watermark/morphmark/morphmark.py (THU-BPM
MarkLLM, Apache-2.0). It transfers beta = r(P_G)*(1-P_G) probability mass
from red to green tokens, with linear/exponential/logarithmic r. It is not a
fixed logit-bias substitute. As in the local source, negative probabilities are
clamped and renormalized when r exceeds one. Its optional EWD detector uses
spike entropy. Request-independent callbacks fix upstream cross-batch mass sums.
"""
import math
import torch

from .ewd import EWDWatermark
from .kgw import KGWWatermark
from .base import DetectionRequirements


class MorphMarkWatermark(EWDWatermark):
    name = "morphmark"
    defaults = {**KGWWatermark.defaults, "gamma": 0.5, "type": "exp", "k_linear": 1.55,
                "k_exp": 1.3, "k_log": 2.15, "p_0": 0.15, "ewd": False,
                "delta_ewd": 1.25}

    def __init__(self, config=None, **kwargs):
        super().__init__(config, **kwargs)
        if self.config["type"] not in ("linear", "exp", "log"):
            raise ValueError("MorphMark type must be linear/exp/log")
        if not 0 <= self.config["p_0"] <= 1:
            raise ValueError("p_0 must be a probability")
        if any(self.config[key] < 0 for key in ("k_linear", "k_exp", "k_log")):
            raise ValueError("MorphMark coefficients must be nonnegative")

    @property
    def detection_requirements(self):
        return super().detection_requirements if self.config["ewd"] else DetectionRequirements()

    def greenlist(self, context, size):
        if self.config["ewd"]:
            return EWDWatermark.greenlist(self, context, size)
        return KGWWatermark.greenlist(self, context, size)

    def apply_logits(self, prompt_ids, generated_ids, logits):
        if logits.ndim != 1:
            raise ValueError("apply_logits expects one [vocab] vector")
        context = list(prompt_ids) + list(generated_ids)
        if len(context) < self.config["prefix_length"]:
            return logits.clone()
        size = self.vocab_size(logits)
        mask = torch.zeros(logits.shape[-1], dtype=torch.bool, device=logits.device)
        mask[self.greenlist(context, size).to(logits.device)] = True
        probabilities = torch.softmax(logits.float(), dim=-1)
        p_green = float(probabilities[mask].sum())
        if p_green < self.config["p_0"] or p_green <= 0 or p_green >= 1:
            return logits.clone()
        kind = self.config["type"]
        if kind == "linear":
            r = self.config["k_linear"] * p_green
        elif kind == "exp":
            r = math.expm1(self.config["k_exp"] * p_green)
        else:
            r = math.log1p(self.config["k_log"] * p_green)
        beta = r * (1 - p_green)
        probabilities[mask] *= 1 + beta / p_green
        probabilities[~mask] *= 1 - beta / (1 - p_green)
        probabilities = probabilities.clamp(min=0)
        probabilities /= probabilities.sum()
        # Keep exact zeros masked (rather than introducing probability by epsilon).
        return probabilities.log()

    def detect(self, prompt_ids, generated_ids, *, text=None, token_entropies=None, **kwargs):
        cls = EWDWatermark if self.config["ewd"] else KGWWatermark
        return cls.detect(self, prompt_ids, generated_ids, text=text,
                          token_entropies=token_entropies, **kwargs)
