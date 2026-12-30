"""Native speculative-watermark selection and model-free calibrated scores."""
import math
import torch

from .base import BaseWatermark, DetectionResult
from ...spec_water.core import SpecWater


class SpecWaterWatermark(BaseWatermark):
    name = "spec_water"
    kind = "speculative"
    defaults = {"algorithm": "iclr26_gumbel", "key": 42, "context_width": 4,
                "synthid_depth": 30, "secondary_key": 538193, "acceptance_key": 7919,
                "detection_tau": .5}

    def __init__(self, config=None, **kwargs):
        super().__init__(config, **kwargs)
        self.native_config = {k: v for k, v in self.config.items() if k != "detection_tau"}
        options = dict(self.native_config)
        self.core = SpecWater(**options)
        if not 0 <= self.config["detection_tau"] <= 1:
            raise ValueError("detection_tau must lie in [0,1]; tune on held-out data")

    def apply_logits(self, prompt_ids, generated_ids, logits):
        raise ValueError("spec_water uses its native draft/rejection plugin, not a logits processor")

    def detect(self, prompt_ids, generated_ids, **kwargs):
        if self.core.method.family == "none":
            return self.unavailable("Watermark plugin disabled")
        size = self.vocab_size()
        scores = []
        for row in self.core.detection_features(prompt_ids, generated_ids):
            context = list(prompt_ids) + list(generated_ids[:row["position"]])
            token = row["token"]
            if not 0 <= token < size:
                raise ValueError("Token outside watermark vocabulary")
            # Ars-tau chooses the draft/target statistic from the acceptance
            # uniform. Its threshold is a held-out detector hyperparameter.
            secondary = self.core.method.coupling == "2keys" and row["acceptance_uniform"] >= self.config["detection_tau"]
            key = self.core.secondary_key if secondary else self.core.key
            family = self.core.method.family
            if family == "gumbel":
                u = float(self.core.uniform(context, size, key=key)[token])
                scores.append(-math.log1p(-u))
            elif family == "gamma":
                order = torch.randperm(size, generator=self.core.rng(context, "gamma", key), device="cpu")
                rank = int((order == token).nonzero()[0])
                scores.append((rank + .5) / size)
            elif family == "synthid":
                rng = self.core.rng(context, "synthid", key)
                scores.append(sum(int(torch.randint(0, 2, (size,), generator=rng, device="cpu")[token])
                                  for _ in range(self.core.depth)) / self.core.depth)
        if not scores:
            return self.unavailable("No fresh continuation contexts")
        return DetectionResult(sum(scores) / len(scores), len(scores),
            {"spec_water_algor": self.core.name, "key_expansion": "spec-water-v1",
             "statistic": "ars_tau" if self.core.method.pseudorandom and self.core.method.family == "gumbel"
                          else "calibrated_feature_mean",
             "learned_bayesian_detector": False, "requires_null_calibration": True,
             "detection_tau": self.config["detection_tau"]})
