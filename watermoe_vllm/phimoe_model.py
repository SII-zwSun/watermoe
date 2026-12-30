"""Phi-3.5-MoE: bias 8/16 experts before the native SparseMixer top-2."""
from vllm.model_executor.models.phimoe import PhiMoE, PhiMoEForCausalLM

from .routed_adapter import adapt_gates, validate_runtime


class WaterMoEPhiMoEForCausalLM(PhiMoEForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        validate_runtime(vllm_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        adapt_gates(self, vllm_config.model_config.hf_text_config,
                    "phimoe", "block_sparse_moe", PhiMoE)
