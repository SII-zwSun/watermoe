"""Reference coupling algorithms from hwq0726/watermark-tradeoff.

Independent implementation of upstream mc_mse, mc_mws, mc_2keys and the two
geometric mixtures.  The essential MSE rule uses CLEAN p/q acceptance while
sampling draft proposals from q_wm.  Its output marginal is intentionally the
MSE watermarked target, not the original p. No native-vLLM acceptance hook is
claimed: a backend must call draft_distribution and speculative_step.
"""
from __future__ import annotations

import torch

from .base import BaseWatermark
from .synthid import SynthIDWatermark
from .exp_gumbel import EXPGumbelWatermark


class WatermarkTradeoffWatermark(BaseWatermark):
    name = "watermark_tradeoff"
    kind = "speculative"
    defaults = {"method": "mc_mse", "base_algorithm": "synthid", "base_config": {},
                "secondary_key": 538193, "pseudo_acceptance": False}

    def __init__(self, config=None, **kwargs):
        super().__init__(config, **kwargs)
        if self.config["method"] not in ("mc_mse", "mc_mws", "mc_2keys", "mc_comb1", "mc_comb2"):
            raise ValueError("Unknown watermark-tradeoff method")
        if self.config["pseudo_acceptance"]:
            raise ValueError("Keyed pseudo acceptance is not supported: use independent acceptance randomness to preserve the coupling law")
        base = self.config["base_algorithm"]
        if base not in ("synthid", "exp_gumbel"):
            raise ValueError("watermark-tradeoff supports synthid or exp_gumbel watermark families")
        cls = SynthIDWatermark if base == "synthid" else EXPGumbelWatermark
        options = {**self.config["base_config"], "temperature": 1.0}
        self.base = cls(options, tokenizer=self.tokenizer, model=self.model, device=self.device)
        secondary = dict(options)
        if base == "synthid":
            secondary["keys"] = [int(k) ^ int(self.config["secondary_key"]) for k in self.base.config["keys"]]
        else:
            secondary["seed"] = int(self.config["secondary_key"])
        self.secondary = cls(secondary, tokenizer=self.tokenizer, model=self.model, device=self.device)
        self.requires_greedy_sampling = self.base.requires_greedy_sampling

    def apply_logits(self, prompt_ids, generated_ids, logits):
        """Bonus token watermark (when all draft proposals are accepted)."""
        self._bind_children()
        return self.base.apply_logits(prompt_ids, generated_ids, logits)

    def _bind_children(self):
        # Runners attach runtime assets after resolving a configuration.
        for child in (self.base, self.secondary):
            child.tokenizer, child.model, child.device = self.tokenizer, self.model, self.device

    def _watermarked(self, probabilities, prompt_ids, generated_ids, secondary=False):
        self._bind_children()
        if not bool(torch.isfinite(probabilities).all()) or bool((probabilities < 0).any()) or float(probabilities.sum()) <= 0:
            raise ValueError("Tradeoff needs a finite nonnegative probability distribution")
        base = self.secondary if secondary else self.base
        raw_logits = torch.where(probabilities > 0, probabilities.log(), float("-inf"))
        logits = base.apply_logits(prompt_ids, generated_ids, raw_logits)
        if base.requires_greedy_sampling:
            result = torch.zeros_like(probabilities)
            result[logits.argmax()] = 1.
            return result
        return logits.softmax(-1).to(probabilities.dtype)

    def draft_distribution(self, q, prompt_ids, generated_ids):
        return self._watermarked(q, prompt_ids, generated_ids)

    @staticmethod
    def mse_target_distribution(p, q, q_watermarked):
        """q_wm*a + (1-sum(q_wm*a))*normalize((p-q)+)."""
        tiny = torch.finfo(p.dtype).tiny
        acceptance = (p / q.clamp_min(tiny)).clamp(max=1.)
        first = q_watermarked * acceptance
        residual = (p - q).clamp_min(0)
        mass = residual.sum()
        if float(mass) <= torch.finfo(p.dtype).eps:
            return first / first.sum().clamp_min(tiny)
        result = first + (1 - first.sum()).clamp_min(0) * residual / mass
        return result / result.sum().clamp_min(tiny)

    def speculative_step(self, p, q, proposal, *, prompt_ids, generated_ids, generator):
        """Accept/reject one q_wm proposal; p and q must be clean probabilities."""
        if p.ndim != 1 or q.shape != p.shape:
            raise ValueError("Tradeoff coupling needs aligned [vocab] clean distributions")
        proposal = int(proposal)
        q_wm = self.draft_distribution(q, prompt_ids, generated_ids)
        method = self.config["method"]
        if method in ("mc_mse", "mc_2keys"):
            target, reference = p, q
        else:
            p_wm = self._watermarked(p, prompt_ids, generated_ids)
            reference = q_wm
            if method == "mc_mws":
                target = p_wm
            else:
                mse = self.mse_target_distribution(p, q, q_wm)
                gamma = .3 if method == "mc_comb1" else .7
                log_mse = torch.where(mse > 0, mse.log(), float("-inf"))
                log_wm = torch.where(p_wm > 0, p_wm.log(), float("-inf"))
                mixture = (1 - gamma) * log_mse + gamma * log_wm
                if not bool(torch.isfinite(mixture).any()):
                    raise RuntimeError("Tradeoff geometric target has disjoint support; choose a nondegenerate watermark family or mc_mse/mc_mws")
                target = mixture.softmax(-1)
        ratio = min(1., float(target[proposal] / reference[proposal].clamp_min(torch.finfo(p.dtype).tiny)))
        draw = float(torch.rand((), generator=generator, device=p.device))
        if draw < ratio:
            return proposal, True
        residual = (target - reference).clamp_min(0)
        if float(residual.sum()) <= torch.finfo(p.dtype).eps:
            # A rejection at zero residual can only be numerical roundoff.
            residual = target.clone()
        residual = residual / residual.sum()
        if method == "mc_2keys":
            residual = self._watermarked(residual, prompt_ids, generated_ids, secondary=True)
        return int(torch.multinomial(residual, 1, generator=generator)), False

    def detect(self, prompt_ids, generated_ids, *, text=None, **kwargs):
        self._bind_children()
        primary = self.base.detect(prompt_ids, generated_ids, text=text, **kwargs)
        primary.details.update({"coupling_method": self.config["method"], "base_algorithm": self.config["base_algorithm"],
                                "requires_calibration_for_coupled_output": True})
        if self.config["method"] == "mc_2keys":
            secondary = self.secondary.detect(prompt_ids, generated_ids, text=text, **kwargs)
            primary.details["secondary_detection"] = secondary.as_dict()
            if primary.available and secondary.available:
                primary.score = max(float(primary.score), float(secondary.score))
                primary.details["statistic"] = "max_primary_secondary_requires_joint_null_calibration"
        return primary
