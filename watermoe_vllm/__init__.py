"""The registration entry point deliberately avoids importing torch/CUDA."""

ARCHITECTURE = "WaterMoEQwen3MoeForCausalLM"
SUPPORTED_VLLM = "0.19.1"


def register():
    from vllm import ModelRegistry
    ModelRegistry.register_model(
        ARCHITECTURE, "watermoe_vllm.model:WaterMoEQwen3MoeForCausalLM"
    )
    ModelRegistry.register_model(
        "WaterMoEDeepseekForCausalLM", "watermoe_vllm.deepseek_model:WaterMoEDeepseekForCausalLM"
    )
    ModelRegistry.register_model(
        "WaterMoEPhiMoEForCausalLM", "watermoe_vllm.phimoe_model:WaterMoEPhiMoEForCausalLM"
    )
    ModelRegistry.register_model(
        "WaterMoEQwen2MoeForCausalLM", "watermoe_vllm.qwen2_model:WaterMoEQwen2MoeForCausalLM"
    )
    from vllm.tokenizers.registry import TokenizerRegistry
    from .deepseek_tokenizer import MODE
    if MODE not in TokenizerRegistry.tokenizers:
        TokenizerRegistry.register(MODE, "watermoe_vllm.deepseek_tokenizer", "DeepseekByteLevelTokenizer")
    # vLLM 0.19.1 also selects its renderer from tokenizer_mode. This model
    # uses the standard HF renderer with our checkpoint-preserving tokenizer.
    from vllm.renderers.registry import RENDERER_REGISTRY
    if MODE not in RENDERER_REGISTRY.renderers:
        RENDERER_REGISTRY.register(MODE, "vllm.renderers.hf", "HfRenderer")
    from .phimoe_tokenizer import MODE as PHI_MODE
    if PHI_MODE not in TokenizerRegistry.tokenizers:
        TokenizerRegistry.register(PHI_MODE, "watermoe_vllm.phimoe_tokenizer", "PhiCheckpointTokenizer")
    if PHI_MODE not in RENDERER_REGISTRY.renderers:
        RENDERER_REGISTRY.register(PHI_MODE, "vllm.renderers.hf", "HfRenderer")
