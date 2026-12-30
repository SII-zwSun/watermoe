"""WaterMoE on native vLLM DeepSeekMoE-16B; shared experts stay always on.

Only the 64-output GateLinear is adapted. SharedFusedMoE and its widened
two-shared-expert MLP, native weights, top-6 dispatch and reductions are retained.
"""
from importlib.metadata import version
import os

from vllm.model_executor.layers.fused_moe import GateLinear
from vllm.model_executor.models.deepseek_v2 import DeepseekForCausalLM, DeepseekV2MoE

from . import SUPPORTED_VLLM
from .core import CoreConfig, ExpertRouter
from .profiles import checkpoint_inventory


class WaterMoEDeepseekGate(GateLinear):
    def forward(self, hidden_states):
        logits, bias = super().forward(hidden_states)
        previous = self._watermoe_previous
        previous_top1 = None if previous is None else previous._watermoe_top1
        if previous is not None and (previous_top1 is None or previous_top1.shape[0] != logits.shape[0]):
            raise RuntimeError("Expert chain token rows changed between adjacent MoE layers")
        logits, top1 = self._watermoe_router.apply(logits, previous_top1, self._watermoe_layer)
        self._watermoe_top1 = top1
        return logits, bias


class WaterMoEDeepseekForCausalLM(DeepseekForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        if version("vllm").split("+")[0] != SUPPORTED_VLLM:
            raise RuntimeError(f"WaterMoE adapter requires vllm=={SUPPORTED_VLLM}")
        parallel = vllm_config.parallel_config
        if (parallel.pipeline_parallel_size != 1 or getattr(parallel, "enable_dbo", False)
                or getattr(parallel, "ubatch_size", 1) > 1):
            raise ValueError("WaterMoE requires PP=1 and DBO disabled")
        if any(getattr(parallel, k, 1) != 1 for k in ("prefill_context_parallel_size", "decode_context_parallel_size")):
            raise ValueError("Context parallel routing has not been validated")
        if getattr(parallel, "use_sequence_parallel_moe", False):
            raise ValueError("DeepSeek sequence-parallel token-row chaining requires a separate adapter")
        if os.environ.get("VLLM_MOE_ROUTING_SIMULATION_STRATEGY"):
            raise ValueError("Unset VLLM_MOE_ROUTING_SIMULATION_STRATEGY")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        config = vllm_config.model_config.hf_text_config
        # Native vLLM defaults to running this model's gate INSIDE the opaque
        # SharedFusedMoE op when shared-expert overlap is enabled. Put the gate
        # back in DeepseekV2MoE.forward so the cross-layer chain is visible to
        # execution/compilation. Use the same native non-overlap path in clean
        # and marked modes. SharedFusedMoE still evaluates both shared experts.
        for layer in self.model.layers:
            block = layer.mlp
            if isinstance(block, DeepseekV2MoE):
                if getattr(block, "is_fusion_moe_shared_experts_enabled", False):
                    raise ValueError("Fused ROCm shared-expert layout needs a separate verified adapter")
                if block.experts.use_overlapped:
                    block.experts.use_overlapped = False
                    block.experts.runner = block.experts._init_runner()
        options = dict(getattr(config, "watermoe", {}))
        enabled = options.pop("enabled", False)
        self.watermoe_num_adapted_layers = 0
        if not enabled:
            return
        inventory = checkpoint_inventory(config.to_dict() if hasattr(config, "to_dict") else vars(config), "deepseek_moe")
        router_config = CoreConfig(**options)
        if router_config.green_fraction != 0.5 or router_config.map_mode != "keyed":
            raise ValueError("DeepSeekMoE requires 32 unique green experts among its 64 routed experts")
        previous, count = None, 0
        for layer in self.model.layers:
            block = layer.mlp
            if not isinstance(block, DeepseekV2MoE):
                continue
            if block.shared_experts is None or block.experts.is_internal_router:
                raise ValueError("DeepSeek WaterMoE requires separate always-on shared experts and an external gate")
            gate = block.gate
            if type(gate) is not GateLinear:
                raise TypeError(f"Unexpected DeepSeek gate implementation: {type(gate)}")
            gate.__class__ = WaterMoEDeepseekGate
            object.__setattr__(gate, "_watermoe_previous", previous)
            object.__setattr__(gate, "_watermoe_router", ExpertRouter(
                64, router_config, device=gate.weight.device, layer_idx=count))
            gate._watermoe_layer, gate._watermoe_top1 = count, None
            previous, count = gate, count + 1
        if count != inventory["moe_layers"] or not count:
            raise RuntimeError(f"Expected {inventory['moe_layers']} DeepSeek MoE gates, adapted {count}")
        self.watermoe_num_adapted_layers = count
