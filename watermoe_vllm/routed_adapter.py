"""External ReplicatedLinear gate adaptation for native Phi and Qwen2 MoE.

Only gate.forward changes. Expert dispatch, SparseMixer/softmax, shared expert
gating, weight names and native weight loaders remain owned by vLLM.
"""
from importlib.metadata import version
import os

from vllm.model_executor.layers.linear import ReplicatedLinear

from . import SUPPORTED_VLLM
from .core import CoreConfig, ExpertRouter
from .profiles import checkpoint_inventory


class WaterMoERoutedGate(ReplicatedLinear):
    def forward(self, hidden_states):
        logits, bias = super().forward(hidden_states)
        previous = self._watermoe_previous
        previous_top1 = None if previous is None else previous._watermoe_top1
        if previous is not None and (previous_top1 is None or previous_top1.shape[0] != logits.shape[0]):
            raise RuntimeError("Expert chain token rows changed between adjacent MoE layers")
        logits, top1 = self._watermoe_router.apply(logits, previous_top1, self._watermoe_layer)
        self._watermoe_top1 = top1
        return logits, bias


def validate_runtime(vllm_config):
    if version("vllm").split("+")[0] != SUPPORTED_VLLM:
        raise RuntimeError(f"WaterMoE adapter requires vllm=={SUPPORTED_VLLM}")
    parallel = vllm_config.parallel_config
    if (parallel.pipeline_parallel_size != 1 or getattr(parallel, "enable_dbo", False)
            or getattr(parallel, "ubatch_size", 1) > 1):
        raise ValueError("WaterMoE requires PP=1 and DBO disabled")
    if any(getattr(parallel, k, 1) != 1 for k in ("prefill_context_parallel_size", "decode_context_parallel_size")):
        raise ValueError("Context parallel routing has not been validated")
    if any(getattr(parallel, k, False) for k in ("enable_expert_parallel", "enable_eplb", "use_sequence_parallel_moe")):
        raise ValueError("Phi/Qwen1.5 require tensor parallelism without EP/EPLB or sequence-parallel MoE")
    if os.environ.get("VLLM_MOE_ROUTING_SIMULATION_STRATEGY"):
        raise ValueError("Unset VLLM_MOE_ROUTING_SIMULATION_STRATEGY")


def adapt_gates(model, config, family, block_attr, block_type):
    inventory = checkpoint_inventory(config.to_dict() if hasattr(config, "to_dict") else vars(config), family)
    options = dict(getattr(config, "watermoe", {}))
    enabled = options.pop("enabled", False)
    model.watermoe_num_adapted_layers = 0
    if not enabled:
        return
    router_config = CoreConfig(**options)
    if router_config.green_fraction != .5 or router_config.map_mode != "keyed":
        raise ValueError("WaterMoE requires exactly half the routed experts green, without duplicates")
    previous = None
    indices = []
    for index, layer in enumerate(model.model.layers):
        block = getattr(layer, block_attr, None)
        if not isinstance(block, block_type):
            continue
        if getattr(block.experts, "is_internal_router", False):
            raise ValueError("WaterMoE requires an external routed-expert gate")
        if family == "qwen2_moe" and block.shared_expert is None:
            raise ValueError("Qwen1.5-MoE requires its native shared expert")
        gate = block.gate
        if type(gate) is not ReplicatedLinear:
            raise TypeError(f"Unexpected {family} gate implementation: {type(gate)}")
        gate.__class__ = WaterMoERoutedGate
        # Chain links must not register previous layers as child modules.
        object.__setattr__(gate, "_watermoe_previous", previous)
        object.__setattr__(gate, "_watermoe_router", ExpertRouter(
            inventory["num_experts"], router_config, device=gate.weight.device, layer_idx=len(indices)))
        gate._watermoe_layer, gate._watermoe_top1 = len(indices), None
        previous = gate
        indices.append(index)
    if not indices or indices != inventory["moe_decoder_layer_indices"]:
        raise RuntimeError(f"Expected {inventory['moe_decoder_layer_indices']} MoE layers, adapted {indices}")
    model.watermoe_num_adapted_layers = len(indices)
