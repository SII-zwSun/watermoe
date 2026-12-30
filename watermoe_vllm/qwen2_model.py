"""Qwen1.5-MoE-A2.7B: bias 30/60 routed experts; preserve shared sigmoid gate."""
from vllm.model_executor.models.qwen2_moe import Qwen2MoeForCausalLM, Qwen2MoeSparseMoeBlock

from .routed_adapter import adapt_gates, validate_runtime


class WaterMoEQwen2MoeForCausalLM(Qwen2MoeForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        validate_runtime(vllm_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        adapt_gates(self, vllm_config.model_config.hf_text_config,
                    "qwen2_moe", "mlp", Qwen2MoeSparseMoeBlock)
