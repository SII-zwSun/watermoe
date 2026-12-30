"""Routing watermark bridge, scored by the mean of all signed token LLRs."""
from __future__ import annotations

import math

from .base import BaseWatermark, DetectionRequirements, DetectionResult


class WaterMoEWatermark(BaseWatermark):
    name = "watermoe"
    kind = "routing"
    # Earlier implementations used a different statistic. Frozen thresholds must
    # not cross this version boundary, even when routing parameters match.
    implementation_version = 2
    defaults = {"bias": .8, "hash_key": 15485863, "green_fraction": .5,
                "map_mode": "keyed", "first_layer": "skip", "score": "llr_mean"}

    def __init__(self, config=None, **kwargs):
        super().__init__(config, **kwargs)
        self.config = {**self.defaults, **self.config}
        if self.config["score"] != "llr_mean":
            raise ValueError("WaterMoE only supports score='llr_mean'; recalibrate old thresholds")
        removed = {"delta_threshold", "calibration_mean", "calibration_std"} & self.config.keys()
        if removed:
            raise ValueError(f"Remove obsolete WaterMoE scoring options: {sorted(removed)}")

    @property
    def detection_requirements(self):
        return DetectionRequirements(evidence_modes=("clean", "watermarked"))

    def routing_config(self):
        return {key: self.config[key] for key in ("bias", "hash_key", "green_fraction", "map_mode", "first_layer")}

    def apply_logits(self, prompt_ids, generated_ids, logits):
        raise RuntimeError("WaterMoE changes expert router logits; install its native vLLM routing adapter")

    def detect(self, prompt_ids, generated_ids, *, clean_logprobs=None, watermarked_logprobs=None,
               token_llrs=None, **kwargs):
        if token_llrs is None:
            if clean_logprobs is None or watermarked_logprobs is None:
                return DetectionResult(None, 0, {"reason": "Need aligned clean and watermarked router teacher-forced continuation log probabilities"}, available=False)
            if len(clean_logprobs) != len(watermarked_logprobs):
                raise ValueError("WaterMoE scoring requires exactly aligned continuation positions")
            token_llrs = [float(w) - float(c) for c, w in zip(clean_logprobs, watermarked_logprobs)]
        values = [float(value) for value in token_llrs]
        if len(values) != len(generated_ids):
            raise ValueError("WaterMoE needs exactly one LLR per generated token, excluding prompt tokens")
        if not all(math.isfinite(v) for v in values):
            raise ValueError("WaterMoE token likelihood ratios must be finite")
        if not values:
            return DetectionResult(None, 0, {"reason": "No continuation token likelihood ratios"}, available=False)
        n = len(values)
        # Include negative and zero LLRs. Scaling before fsum also avoids an
        # overflowing intermediate sum for large but individually finite LLRs.
        score = math.fsum(value / n for value in values)
        return DetectionResult(score, n, {"llr_mean": score, "score_method": "llr_mean"})
