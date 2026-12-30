"""Framework-independent WaterMoE routing and likelihood statistics.

The paper's green set is indexed by the *same token's previous MoE layer*
post-bias top-1 expert. It is independent of token IDs and sequence positions.
Maps are generated on the CPU at construction; routing contains tensor operations
only, so batching, chunked prefill and speculative verification use the same rule.

The original Qwen2 implementation has a separate 60-expert map, biases its first
layer, and contains repeated expert IDs. ``legacy60`` with ``first_layer='map'``
preserves those exact scatter-add semantics for reproducibility. The default
``keyed`` map supports Qwen3's 128 experts and skips the first MoE layer as in
Eq. (1) of the paper. No vLLM or MarkLLM imports are needed here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
from typing import Sequence

import torch


@dataclass(frozen=True)
class CoreConfig:
    bias: float = 0.8
    hash_key: int | str = 15485863
    green_fraction: float = 0.5
    map_mode: str = "keyed"
    first_layer: str = "skip"

    def __post_init__(self) -> None:
        if not math.isfinite(self.bias) or self.bias < 0:
            raise ValueError("bias must be finite and nonnegative")
        if not math.isfinite(self.green_fraction) or not 0 < self.green_fraction < 1:
            raise ValueError("green_fraction must be strictly between zero and one")
        if self.map_mode not in {"keyed", "legacy60"}:
            raise ValueError("map_mode must be 'keyed' or 'legacy60'")
        if self.first_layer not in {"skip", "map"}:
            raise ValueError("first_layer must be 'skip' or 'map'")
        if not isinstance(self.hash_key, (int, str)):
            raise TypeError("hash_key must be an integer or string")


def _layer_seed(hash_key: int | str, layer_idx: int) -> int:
    # This hash is evaluated once, offline, rather than in the decoding path.
    key = f"watermoe-vllm:keyed-v1:{type(hash_key).__name__}:{hash_key}:{layer_idx}"
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def make_expert_map(
    num_experts: int,
    config: CoreConfig,
    layer_idx: int,
    *,
    device: torch.device | str | int | None = None,
) -> torch.Tensor:
    """Return [E + 1, G] IDs; row zero represents the first-layer sentinel.

    Each keyed row samples G unique experts without replacement, which gives
    equal green probability to every expert over the map-generation randomness.
    Layer number and secret key independently determine the offline map.
    """
    if num_experts < 2:
        raise ValueError("num_experts must be at least two")
    if layer_idx < 0:
        raise ValueError("layer_idx must be nonnegative")
    if config.map_mode == "legacy60":
        if num_experts != 60 or config.green_fraction != 0.5:
            raise ValueError("legacy60 requires exactly 60 experts and green_fraction=0.5")
        expert_map = torch.tensor(_LEGACY_QWEN60_MAP, dtype=torch.long, device="cpu")
    else:
        green_count = int(num_experts * config.green_fraction)
        if not 1 <= green_count < num_experts:
            raise ValueError("green_fraction must select at least one and fewer than all experts")
        generator = torch.Generator(device="cpu")
        generator.manual_seed(_layer_seed(config.hash_key, layer_idx))
        expert_map = torch.stack([
            torch.randperm(num_experts, generator=generator, device="cpu")[:green_count]
            for _ in range(num_experts + 1)
        ])
    return expert_map.to(device=device) if device is not None else expert_map


class ExpertRouter:
    """One layer's precomputed green map and compile-safe routing operation.

    ``layer_idx`` is the zero-based MoE-layer ordinal, not the decoder-layer
    position. Construct one instance per gate on that gate's device. The optional
    layer argument to ``apply`` verifies that a cached map is never used for a
    different layer. ``previous_experts=None`` identifies the first MoE layer.
    """

    def __init__(
        self,
        num_experts: int,
        config: CoreConfig | None = None,
        *,
        device: torch.device | str | int | None = None,
        layer_idx: int = 0,
    ) -> None:
        self.num_experts = num_experts
        self.config = config or CoreConfig()
        self.layer_idx = layer_idx
        self.expert_map = make_expert_map(num_experts, self.config, layer_idx, device=device)

    def apply(
        self,
        router_logits: torch.Tensor,
        previous_experts: torch.Tensor | None,
        layer_idx: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bias logits before softmax/top-k, then return logits and top-1 IDs.

        Rows correspond to packed input tokens; there is deliberately no global
        request state or token-step counter. Native expert dispatch, top-k weight
        normalization, and physical expert placement remain the backend's job.
        """
        if layer_idx is not None and layer_idx != self.layer_idx:
            raise ValueError("layer_idx differs from the layer used to precompute this router")
        if router_logits.ndim != 2 or router_logits.shape[-1] != self.num_experts:
            raise ValueError("router_logits must have shape [tokens, num_experts]")
        if self.expert_map.device != router_logits.device:
            raise ValueError("the expert map and router_logits must be on the same device")
        if previous_experts is None and self.config.first_layer == "skip":
            return router_logits, torch.argmax(router_logits, dim=-1)
        if previous_experts is None:
            map_rows = torch.zeros(router_logits.shape[0], dtype=torch.long, device=router_logits.device)
        else:
            if previous_experts.ndim != 1 or previous_experts.shape[0] != router_logits.shape[0]:
                raise ValueError("previous_experts must contain one expert ID for each input token")
            if previous_experts.dtype != torch.long:
                raise ValueError("previous_experts must have dtype torch.long")
            map_rows = previous_experts + 1
        green_experts = self.expert_map[map_rows]
        # scatter_add, rather than assignment, preserves duplicate-ID behavior
        # in the historical map; keyed maps contain no duplicated expert IDs.
        increments = torch.full_like(green_experts, self.config.bias, dtype=router_logits.dtype)
        biased_logits = router_logits.scatter_add(1, green_experts, increments)
        return biased_logits, torch.argmax(biased_logits, dim=-1)


def _finite_values(values: Sequence[float] | torch.Tensor, label: str) -> list[float]:
    result = values.detach().cpu().reshape(-1).tolist() if isinstance(values, torch.Tensor) else list(values)
    if not result:
        raise ValueError(f"{label} must contain at least one scored token")
    result = [float(value) for value in result]
    if not all(math.isfinite(value) for value in result):
        raise ValueError(f"{label} contains non-finite or unavailable log probabilities")
    return result


def likelihood_statistics(
    watermarked_logprobs: Sequence[float] | torch.Tensor,
    clean_logprobs: Sequence[float] | torch.Tensor,
    *,
    return_token_scores: bool = False,
) -> dict:
    """Compute LLR statistics on identically tokenized continuation positions.

    The sequence score is the mean of all signed continuation LLRs.
    The caller must exclude prompt positions before passing these two arrays.
    Values must be raw model log probabilities, without temperature/top-p/top-k
    sampling transformations, for the same observed next tokens in both modes.
    """
    water = _finite_values(watermarked_logprobs, "watermarked_logprobs")
    clean = _finite_values(clean_logprobs, "clean_logprobs")
    if len(water) != len(clean):
        raise ValueError("both routing modes must score exactly the same continuation token positions")
    differences = [biased - base for biased, base in zip(water, clean)]
    result = {
        "num_tokens": len(differences),
        "llr_mean": math.fsum(value / len(differences) for value in differences),
        "watermarked_nll": -math.fsum(water) / len(water),
        "clean_nll": -math.fsum(clean) / len(clean),
    }
    if return_token_scores:
        result["token_llr"] = differences
    return result


def continuation_logprobs(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    prompt_length: int,
) -> torch.Tensor:
    """Extract correctly shifted continuation likelihoods for HF parity tests.

    ``logits[..., t, :]`` predicts ``input_ids[..., t + 1]``. A prompt of length
    P means the first scored position is t=P-1, including its first generated
    token. The first token of a prompt-free sequence has no available context
    prediction and is therefore omitted.
    """
    if input_ids.ndim != 2 or logits.ndim != 3 or logits.shape[:2] != input_ids.shape:
        raise ValueError("expected input_ids [batch, sequence] and logits [batch, sequence, vocabulary]")
    if not 0 <= prompt_length <= input_ids.shape[1]:
        raise ValueError("prompt_length must be within the sequence")
    shifted_logits = logits[:, :-1, :].float()
    targets = input_ids[:, 1:]
    logprobs = torch.log_softmax(shifted_logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return logprobs[:, max(prompt_length - 1, 0):]


# Historical table from watermark/watermoe/watermoe_qwen.py (Apache-2.0).
# Keep repeated entries: old RouterHook uses scatter_add_ and adds their bias twice.
_LEGACY_QWEN60_MAP = (
    (3, 11, 17, 22, 28, 31, 36, 41, 47, 52, 5, 9, 14, 19, 24, 29, 34, 39, 44, 49, 1, 7, 13, 18, 26, 33, 38, 46, 50, 57),
    (42, 7, 19, 55, 3, 28, 14, 36, 9, 48, 31, 22, 5, 51, 17, 26, 44, 11, 39, 0, 58, 34, 20, 47, 15, 29, 8, 52, 24, 1),
    (7, 19, 55, 3, 28, 14, 36, 9, 48, 31, 22, 5, 51, 17, 26, 44, 11, 39, 0, 58, 34, 20, 47, 15, 29, 8, 52, 24, 1, 40),
    (19, 55, 3, 28, 14, 36, 9, 48, 31, 22, 5, 51, 17, 26, 44, 11, 39, 0, 58, 34, 20, 47, 15, 29, 8, 52, 24, 1, 40, 6),
    (55, 3, 28, 14, 36, 9, 48, 31, 22, 5, 51, 17, 26, 44, 11, 39, 0, 58, 34, 20, 47, 15, 29, 8, 52, 24, 1, 40, 6, 46),
    (3, 28, 14, 36, 9, 48, 31, 22, 5, 51, 17, 26, 44, 11, 39, 0, 58, 34, 20, 47, 15, 29, 8, 52, 24, 1, 40, 6, 46, 13),
    (28, 14, 36, 9, 48, 31, 22, 5, 51, 17, 26, 44, 11, 39, 0, 58, 34, 20, 47, 15, 29, 8, 52, 24, 1, 40, 6, 46, 13, 57),
    (14, 36, 9, 48, 31, 22, 5, 51, 17, 26, 44, 11, 39, 0, 58, 34, 20, 47, 15, 29, 8, 52, 24, 1, 40, 6, 46, 13, 57, 32),
    (36, 9, 48, 31, 22, 5, 51, 17, 26, 44, 11, 39, 0, 58, 34, 20, 47, 15, 29, 8, 52, 24, 1, 40, 6, 46, 13, 57, 32, 10),
    (9, 48, 31, 22, 5, 51, 17, 26, 44, 11, 39, 0, 58, 34, 20, 47, 15, 29, 8, 52, 24, 1, 40, 6, 46, 13, 57, 32, 10, 53),
    (48, 31, 22, 5, 51, 17, 26, 44, 11, 39, 0, 58, 34, 20, 47, 15, 29, 8, 52, 24, 1, 40, 6, 46, 13, 57, 32, 10, 53, 21),
    (31, 22, 5, 51, 17, 26, 44, 11, 39, 0, 58, 34, 20, 47, 15, 29, 8, 52, 24, 1, 40, 6, 46, 13, 57, 32, 10, 53, 21, 18),
    (22, 5, 51, 17, 26, 44, 11, 39, 0, 58, 34, 20, 47, 15, 29, 8, 52, 24, 1, 40, 6, 46, 13, 57, 32, 10, 53, 21, 18, 27),
    (5, 51, 17, 26, 44, 11, 39, 0, 58, 34, 20, 47, 15, 29, 8, 52, 24, 1, 40, 6, 46, 13, 57, 32, 10, 53, 21, 18, 27, 16),
    (51, 17, 26, 44, 11, 39, 0, 58, 34, 20, 47, 15, 29, 8, 52, 24, 1, 40, 6, 46, 13, 57, 32, 10, 53, 21, 18, 27, 16, 12),
    (17, 26, 44, 11, 39, 0, 58, 34, 20, 47, 15, 29, 8, 52, 24, 1, 40, 6, 46, 13, 57, 32, 10, 53, 21, 18, 27, 16, 12, 4),
    (26, 44, 11, 39, 0, 58, 34, 20, 47, 15, 29, 8, 52, 24, 1, 40, 6, 46, 13, 57, 32, 10, 53, 21, 18, 27, 16, 12, 4, 54),
    (44, 11, 39, 0, 58, 34, 20, 47, 15, 29, 8, 52, 24, 1, 40, 6, 46, 13, 57, 32, 10, 53, 21, 18, 27, 16, 12, 4, 54, 23),
    (11, 39, 0, 58, 34, 20, 47, 15, 29, 8, 52, 24, 1, 40, 6, 46, 13, 57, 32, 10, 53, 21, 18, 27, 16, 12, 4, 54, 23, 56),
    (39, 0, 58, 34, 20, 47, 15, 29, 8, 52, 24, 1, 40, 6, 46, 13, 57, 32, 10, 53, 21, 18, 27, 16, 12, 4, 54, 23, 56, 2),
    (0, 58, 34, 20, 47, 15, 29, 8, 52, 24, 1, 40, 6, 46, 13, 57, 32, 10, 53, 21, 18, 27, 16, 12, 4, 54, 23, 56, 2, 25),
    (58, 34, 20, 47, 15, 29, 8, 52, 24, 1, 40, 6, 46, 13, 57, 32, 10, 53, 21, 18, 27, 16, 12, 4, 54, 23, 56, 2, 25, 30),
    (34, 20, 47, 15, 29, 8, 52, 24, 1, 40, 6, 46, 13, 57, 32, 10, 53, 21, 18, 27, 16, 12, 4, 54, 23, 56, 2, 25, 30, 35),
    (20, 47, 15, 29, 8, 52, 24, 1, 40, 6, 46, 13, 57, 32, 10, 53, 21, 18, 27, 16, 12, 4, 54, 23, 56, 2, 25, 30, 35, 37),
    (47, 15, 29, 8, 52, 24, 1, 40, 6, 46, 13, 57, 32, 10, 53, 21, 18, 27, 16, 12, 4, 54, 23, 56, 2, 25, 30, 35, 37, 41),
    (15, 29, 8, 52, 24, 1, 40, 6, 46, 13, 57, 32, 10, 53, 21, 18, 27, 16, 12, 4, 54, 23, 56, 2, 25, 30, 35, 37, 41, 45),
    (29, 8, 52, 24, 1, 40, 6, 46, 13, 57, 32, 10, 53, 21, 18, 27, 16, 12, 4, 54, 23, 56, 2, 25, 30, 35, 37, 41, 45, 49),
    (8, 52, 24, 1, 40, 6, 46, 13, 57, 32, 10, 53, 21, 18, 27, 16, 12, 4, 54, 23, 56, 2, 25, 30, 35, 37, 41, 45, 49, 50),
    (52, 24, 1, 40, 6, 46, 13, 57, 32, 10, 53, 21, 18, 27, 16, 12, 4, 54, 23, 56, 2, 25, 30, 35, 37, 41, 45, 49, 50, 59),
    (24, 1, 40, 6, 46, 13, 57, 32, 10, 53, 21, 18, 27, 16, 12, 4, 54, 23, 56, 2, 25, 30, 35, 37, 41, 45, 49, 50, 59, 38),
    (1, 40, 6, 46, 13, 57, 32, 10, 53, 21, 18, 27, 16, 12, 4, 54, 23, 56, 2, 25, 30, 35, 37, 41, 45, 49, 50, 59, 38, 33),
    (40, 6, 46, 13, 57, 32, 10, 53, 21, 18, 27, 16, 12, 4, 54, 23, 56, 2, 25, 30, 35, 37, 41, 45, 49, 50, 59, 38, 33, 43),
    (6, 46, 13, 57, 32, 10, 53, 21, 18, 27, 16, 12, 4, 54, 23, 56, 2, 25, 30, 35, 37, 41, 45, 49, 50, 59, 38, 33, 43, 16),
    (46, 13, 57, 32, 10, 53, 21, 18, 27, 16, 12, 4, 54, 23, 56, 2, 25, 30, 35, 37, 41, 45, 49, 50, 59, 38, 33, 43, 16, 52),
    (13, 57, 32, 10, 53, 21, 18, 27, 16, 12, 4, 54, 23, 56, 2, 25, 30, 35, 37, 41, 45, 49, 50, 59, 38, 33, 43, 16, 52, 9),
    (57, 32, 10, 53, 21, 18, 27, 16, 12, 4, 54, 23, 56, 2, 25, 30, 35, 37, 41, 45, 49, 50, 59, 38, 33, 43, 16, 52, 9, 48),
    (32, 10, 53, 21, 18, 27, 16, 12, 4, 54, 23, 56, 2, 25, 30, 35, 37, 41, 45, 49, 50, 59, 38, 33, 43, 16, 52, 9, 48, 31),
    (10, 53, 21, 18, 27, 16, 12, 4, 54, 23, 56, 2, 25, 30, 35, 37, 41, 45, 49, 50, 59, 38, 33, 43, 16, 52, 9, 48, 31, 22),
    (53, 21, 18, 27, 16, 12, 4, 54, 23, 56, 2, 25, 30, 35, 37, 41, 45, 49, 50, 59, 38, 33, 43, 16, 52, 9, 48, 31, 22, 5),
    (21, 18, 27, 16, 12, 4, 54, 23, 56, 2, 25, 30, 35, 37, 41, 45, 49, 50, 59, 38, 33, 43, 16, 52, 9, 48, 31, 22, 5, 51),
    (18, 27, 16, 12, 4, 54, 23, 56, 2, 25, 30, 35, 37, 41, 45, 49, 50, 59, 38, 33, 43, 16, 52, 9, 48, 31, 22, 5, 51, 17),
    (27, 16, 12, 4, 54, 23, 56, 2, 25, 30, 35, 37, 41, 45, 49, 50, 59, 38, 33, 43, 16, 52, 9, 48, 31, 22, 5, 51, 17, 26),
    (16, 12, 4, 54, 23, 56, 2, 25, 30, 35, 37, 41, 45, 49, 50, 59, 38, 33, 43, 16, 52, 9, 48, 31, 22, 5, 51, 17, 26, 44),
    (12, 4, 54, 23, 56, 2, 25, 30, 35, 37, 41, 45, 49, 50, 59, 38, 33, 43, 16, 52, 9, 48, 31, 22, 5, 51, 17, 26, 44, 11),
    (4, 54, 23, 56, 2, 25, 30, 35, 37, 41, 45, 49, 50, 59, 38, 33, 43, 16, 52, 9, 48, 31, 22, 5, 51, 17, 26, 44, 11, 39),
    (54, 23, 56, 2, 25, 30, 35, 37, 41, 45, 49, 50, 59, 38, 33, 43, 16, 52, 9, 48, 31, 22, 5, 51, 17, 26, 44, 11, 39, 0),
    (23, 56, 2, 25, 30, 35, 37, 41, 45, 49, 50, 59, 38, 33, 43, 16, 52, 9, 48, 31, 22, 5, 51, 17, 26, 44, 11, 39, 0, 58),
    (56, 2, 25, 30, 35, 37, 41, 45, 49, 50, 59, 38, 33, 43, 16, 52, 9, 48, 31, 22, 5, 51, 17, 26, 44, 11, 39, 0, 58, 34),
    (2, 25, 30, 35, 37, 41, 45, 49, 50, 59, 38, 33, 43, 16, 52, 9, 48, 31, 22, 5, 51, 17, 26, 44, 11, 39, 0, 58, 34, 20),
    (25, 30, 35, 37, 41, 45, 49, 50, 59, 38, 33, 43, 16, 52, 9, 48, 31, 22, 5, 51, 17, 26, 44, 11, 39, 0, 58, 34, 20, 47),
    (30, 35, 37, 41, 45, 49, 50, 59, 38, 33, 43, 16, 52, 9, 48, 31, 22, 5, 51, 17, 26, 44, 11, 39, 0, 58, 34, 20, 47, 15),
    (35, 37, 41, 45, 49, 50, 59, 38, 33, 43, 16, 52, 9, 48, 31, 22, 5, 51, 17, 26, 44, 11, 39, 0, 58, 34, 20, 47, 15, 29),
    (37, 41, 45, 49, 50, 59, 38, 33, 43, 16, 52, 9, 48, 31, 22, 5, 51, 17, 26, 44, 11, 39, 0, 58, 34, 20, 47, 15, 29, 8),
    (41, 45, 49, 50, 59, 38, 33, 43, 16, 52, 9, 48, 31, 22, 5, 51, 17, 26, 44, 11, 39, 0, 58, 34, 20, 47, 15, 29, 8, 52),
    (45, 49, 50, 59, 38, 33, 43, 16, 52, 9, 48, 31, 22, 5, 51, 17, 26, 44, 11, 39, 0, 58, 34, 20, 47, 15, 29, 8, 52, 24),
    (49, 50, 59, 38, 33, 43, 16, 52, 9, 48, 31, 22, 5, 51, 17, 26, 44, 11, 39, 0, 58, 34, 20, 47, 15, 29, 8, 52, 24, 1),
    (50, 59, 38, 33, 43, 16, 52, 9, 48, 31, 22, 5, 51, 17, 26, 44, 11, 39, 0, 58, 34, 20, 47, 15, 29, 8, 52, 24, 1, 40),
    (59, 38, 33, 43, 16, 52, 9, 48, 31, 22, 5, 51, 17, 26, 44, 11, 39, 0, 58, 34, 20, 47, 15, 29, 8, 52, 24, 1, 40, 6),
    (38, 33, 43, 16, 52, 9, 48, 31, 22, 5, 51, 17, 26, 44, 11, 39, 0, 58, 34, 20, 47, 15, 29, 8, 52, 24, 1, 40, 6, 46),
    (33, 43, 16, 52, 9, 48, 31, 22, 5, 51, 17, 26, 44, 11, 39, 0, 58, 34, 20, 47, 15, 29, 8, 52, 24, 1, 40, 6, 46, 13),
    (43, 16, 52, 9, 48, 31, 22, 5, 51, 17, 26, 44, 11, 39, 0, 58, 34, 20, 47, 15, 29, 8, 52, 24, 1, 40, 6, 46, 13, 57),
)
