"""Independent implementations of Hu & Huang (2024) and He et al. (2026).

Paper equations, not upstream code, define the coupling. Key expansion is a
versioned local implementation, not bit-for-bit parity with either repository.
Only probability vectors enter this layer: temperature/filtering happen once,
before watermarking, on both target and draft.
"""
from __future__ import annotations

import hashlib
import json
import math

import torch

from . import resolve


def normalize(p):
    if not bool(torch.isfinite(p).all()) or bool((p < 0).any()) or not bool(p.sum() > 0):
        raise ValueError("Expected finite nonnegative nonempty probability mass")
    return p / p.sum()


class SpecWater:
    def __init__(self, algorithm, *, key=42, context_width=4, synthid_depth=30,
                 secondary_key=538193, acceptance_key=7919, vocab_size=None):
        self.name, self.method = algorithm, resolve(algorithm)
        if not isinstance(context_width, int) or context_width < 1:
            raise ValueError("context_width must be a positive integer")
        if not isinstance(synthid_depth, int) or synthid_depth < 1:
            raise ValueError("synthid_depth must be a positive integer")
        if len({int(key), int(secondary_key), int(acceptance_key)}) != 3:
            raise ValueError("Draft, residual and acceptance keys must be distinct")
        self.key, self.secondary_key, self.acceptance_key = int(key), int(secondary_key), int(acceptance_key)
        self.context_width, self.depth = context_width, synthid_depth
        if vocab_size is not None and (not isinstance(vocab_size, int) or vocab_size < 1):
            raise ValueError("vocab_size must be a positive integer")
        self.vocab_size = vocab_size

    def code(self, context):
        return tuple(context[-self.context_width:])

    def skipped(self, prompt, generated):
        context = list(prompt) + list(generated)
        if len(context) < self.context_width:
            return True
        current = self.code(context)
        # Only actually emitted continuation contexts are history. Speculative
        # suffixes are reconstructed, so rejection, preemption and batch moves
        # cannot commit unused draft codes. History is unbounded as in Alg. 1.
        return any(self.code(context[:len(prompt) + i]) == current
                   for i in range(len(generated)) if len(prompt) + i >= self.context_width)

    def rng(self, context, stream, key=None):
        payload = ["spec-water-v1", self.key if key is None else key, stream, self.code(context)]
        digest = hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).digest()
        return torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "little") % (2**63 - 1))

    def uniform(self, context, count, stream="gumbel", key=None):
        return torch.rand(count, generator=self.rng(context, stream, key),
                          dtype=torch.float64, device="cpu").clamp_(1e-15, 1 - 1e-15)

    def reweight(self, p, prompt, generated, *, secondary=False):
        if self.method.family == "none" or self.skipped(prompt, generated):
            return p.clone()
        context = list(prompt) + list(generated)
        key = self.secondary_key if secondary else self.key
        size = p.numel()
        if self.method.family == "gumbel":
            u = self.uniform(context, size, key=key).to(p.device)
            winner = (p.double().log() - (-u.log()).log()).argmax()
            return torch.zeros_like(p).scatter_(0, winner.reshape(1), 1.)
        if self.method.family == "gamma":
            order = torch.randperm(size, generator=self.rng(context, "gamma", key), device="cpu").to(p.device)
            cdf = (2 * p[order].double().cumsum(0) - 1).clamp_min(0)
            weights = cdf - torch.cat((cdf.new_zeros(1), cdf[:-1]))
            result = torch.empty_like(p)
            result[order] = weights.to(p.dtype)
            return normalize(result)
        result = p.double()
        rng = self.rng(context, "synthid", key)
        for _ in range(self.depth):
            g = torch.randint(0, 2, (size,), generator=rng, device="cpu").to(p.device, result.dtype)
            result = result * (1 + g - (result * g).sum().clamp(0, 1))
        return normalize(result).to(p.dtype)

    def distributions(self, p, q, prompt, generated):
        """Return (proposal, acceptance numerator, denominator, residual).

        MSE uses CLEAN p/q, although the proposal is watermarked. Replacing q
        with q_wm here would implement a different algorithm.
        """
        q_wm = self.reweight(q, prompt, generated)
        coupling = self.method.coupling
        if coupling == "standard":
            target, reference = p, q
        elif coupling in ("mse", "2keys"):
            target, reference = p, q
        else:
            p_wm = self.reweight(p, prompt, generated)
            target, reference = p_wm, q_wm
            if coupling in ("comb1", "comb2"):
                accept = torch.minimum(torch.ones_like(p), p / q.clamp_min(torch.finfo(q.dtype).tiny))
                residual = (p - q).clamp_min(0)
                rejected_mass = (1 - (q_wm * accept).sum()).clamp_min(0)
                mse = q_wm * accept
                if bool(rejected_mass > 0) and bool(residual.sum() > 0):
                    mse = mse + rejected_mass * normalize(residual)
                gamma = .3 if coupling == "comb1" else .7
                mixed = (1 - gamma) * mse.log() + gamma * p_wm.log()
                if not bool(torch.isfinite(mixed).any()):
                    raise ValueError("Geometric mixture has disjoint support")
                target = mixed.softmax(-1)
        residual = (target - reference).clamp_min(0)
        if coupling == "2keys" and bool(residual.sum() > 0):
            residual = self.reweight(normalize(residual), prompt, generated, secondary=True)
        return q_wm, target, reference, residual

    @staticmethod
    def sample(p, generator=None):
        return int(torch.multinomial(normalize(p), 1, generator=generator).item())

    def step(self, p, q, proposal, prompt, generated, generator=None):
        _, target, reference, residual = self.distributions(p, q, prompt, generated)
        if not bool(reference[proposal] > 0):
            raise ValueError("Proposal has zero reference probability")
        acceptance = min(1., float(target[proposal] / reference[proposal]))
        if self.method.pseudorandom and not self.skipped(prompt, generated):
            coin = float(self.uniform(list(prompt) + list(generated), 1, "acceptance", self.acceptance_key)[0])
        else:
            coin = float(torch.rand((), device=p.device, generator=generator))
        if coin < acceptance:
            return int(proposal), True
        if not bool(residual.sum() > 0):
            raise RuntimeError("Rejection with empty residual; inconsistent probability vectors")
        return self.sample(residual, generator), False

    def bonus(self, p, prompt, generated, generator=None):
        # 2026 uses an independent target/residual key; 2024 uses the draft key.
        weights = self.reweight(p, prompt, generated, secondary=self.method.coupling == "2keys")
        return self.sample(weights, generator)

    def detection_features(self, prompt, generated):
        """Recover source-key features and acceptance coins without model calls.

        Bayes-MLP needs a trained checkpoint; these features expose its inputs,
        rather than claiming a mean detector is the paper's learned detector.
        """
        rows = []
        for i, token in enumerate(generated):
            prefix = generated[:i]
            if self.skipped(prompt, prefix):
                continue
            context = list(prompt) + list(prefix)
            rows.append({"position": i, "token": int(token),
                         "acceptance_uniform": float(self.uniform(context, 1, "acceptance", self.acceptance_key)[0])})
        return rows


def probabilities(logits, sampling, generated_count=0):
    """Common clean distribution for both models, before watermarking."""
    temperature = float(sampling.temperature)
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError("spec_water requires finite temperature > 0")
    scores = logits.float().clone() / temperature
    if generated_count < sampling.min_tokens:
        for token in sampling.all_stop_token_ids:
            if 0 <= token < scores.numel():
                scores[token] = -torch.inf
    k = sampling.top_k
    if 0 < k < scores.numel():
        scores[scores < scores.topk(k).values[-1]] = -torch.inf
    if sampling.top_p < 1:
        ordered, indices = scores.sort(descending=True)
        remove = ordered.softmax(-1).cumsum(0) - ordered.softmax(-1) >= sampling.top_p
        scores[indices[remove]] = -torch.inf
    return normalize(scores.softmax(-1))
