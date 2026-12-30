"""vLLM 0.19.1 Qwen3 adapter, before FusedMoE top-k/dispatch.

ReplicatedLinear instances retain their parameters, weight loader, and names.
No Transformers hooks or output-vocabulary logits processors are involved.
"""
from importlib.metadata import version
import os

import torch
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.models.qwen3_moe import Qwen3MoeForCausalLM

from . import SUPPORTED_VLLM
from .core import CoreConfig, ExpertRouter


class WaterMoEGate(ReplicatedLinear):
    def forward(self, hidden_states):
        logits, bias = super().forward(hidden_states)
        previous = self._watermoe_previous
        previous_top1 = None if previous is None else previous._watermoe_top1
        if previous is not None and previous_top1.shape[0] != logits.shape[0]:
            raise RuntimeError("Expert chain token rows changed between adjacent MoE layers")
        logits, top1 = self._watermoe_router.apply(
            logits, previous_top1, self._watermoe_layer
        )
        self._watermoe_top1 = top1
        return logits, bias


class WaterMoEQwen3MoeForCausalLM(Qwen3MoeForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        installed = version("vllm").split("+")[0]
        if installed != SUPPORTED_VLLM:
            raise RuntimeError(f"WaterMoE adapter requires vllm=={SUPPORTED_VLLM}; found {installed}")
        parallel = vllm_config.parallel_config
        if parallel.pipeline_parallel_size != 1 or getattr(parallel, "enable_dbo", False) or getattr(parallel, "ubatch_size", 1) > 1:
            raise ValueError("WaterMoE requires PP=1 and DBO disabled")
        if any(getattr(parallel, field, 1) != 1 for field in ("prefill_context_parallel_size", "decode_context_parallel_size")):
            raise ValueError("Context parallel routing has not been validated")
        if os.environ.get("VLLM_MOE_ROUTING_SIMULATION_STRATEGY"):
            raise ValueError("Routing simulation overrides expert selection; unset VLLM_MOE_ROUTING_SIMULATION_STRATEGY")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        config = vllm_config.model_config.hf_text_config
        options = dict(getattr(config, "watermoe", {}))
        enabled = options.pop("enabled", False)
        self.watermoe_num_adapted_layers = 0
        if not enabled:
            return  # Exactly the stock Qwen3 MoE forward for clean generation.
        router_config = CoreConfig(**options)
        if config.num_experts != 128 or router_config.green_fraction != 0.5 or router_config.map_mode != "keyed":
            raise ValueError("The Qwen3 adapter requires 128 experts and exactly 64 unique green experts per row")
        previous = None
        count = 0
        for layer in self.model.layers:
            block = layer.mlp
            if block.__class__.__name__ != "Qwen3MoeSparseMoeBlock":
                continue
            if getattr(block, "shared_expert", None) is not None or getattr(block.experts, "use_overlapped", False):
                raise ValueError("Shared/overlapped router execution needs its own verified adapter")
            gate = block.gate
            if type(gate) is not ReplicatedLinear:
                raise TypeError(f"Unexpected Qwen3 gate implementation: {type(gate)}")
            gate.__class__ = WaterMoEGate
            # Bypass Module.__setattr__: this reference is a chain edge, not a
            # registered child. Registering it changes state_dict/weight names.
            object.__setattr__(gate, "_watermoe_previous", previous)
            object.__setattr__(gate, "_watermoe_router", ExpertRouter(
                config.num_experts, router_config, device=gate.weight.device,
                layer_idx=count,
            ))
            gate._watermoe_layer = count
            gate._watermoe_top1 = None
            previous = gate
            count += 1
        if count == 0:
            raise RuntimeError("No Qwen3 MoE gates were adapted; refusing silent clean generation")
        self.watermoe_num_adapted_layers = count
