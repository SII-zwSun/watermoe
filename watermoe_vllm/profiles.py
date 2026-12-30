"""Checkpoint contracts shared by the driver and model adapters (no CUDA)."""
from __future__ import annotations

ARCHITECTURES = {
    "qwen3_moe": "WaterMoEQwen3MoeForCausalLM",
    "deepseek_moe": "WaterMoEDeepseekForCausalLM",
    "phimoe": "WaterMoEPhiMoEForCausalLM",
    "qwen2_moe": "WaterMoEQwen2MoeForCausalLM",
}


def moe_layer_indices(model):
    layers = model["num_hidden_layers"]
    if model.get("model_type") == "deepseek":
        first = model.get("first_k_dense_replace", 0)
        frequency = model.get("moe_layer_freq", 1)
        return [i for i in range(layers) if i >= first and i % frequency == 0]
    if model.get("model_type") == "qwen2_moe":
        dense = model.get("mlp_only_layers", [])
        step = model.get("decoder_sparse_step", 1)
        return [i for i in range(layers) if i not in dense and (i + 1) % step == 0]
    return list(range(layers))


def checkpoint_inventory(model, family):
    if family == "qwen3_moe":
        if model.get("model_type") != "qwen3_moe" or model.get("num_experts") != 128:
            raise ValueError("The Qwen3 adapter expects the Qwen3-30B-A3B 128-expert checkpoint")
        experts, shared = 128, 0
    elif family == "deepseek_moe":
        if (model.get("model_type") != "deepseek" or model.get("n_routed_experts") != 64
                or model.get("n_shared_experts") != 2 or model.get("num_experts_per_tok") != 6):
            raise ValueError("The DeepSeekMoE-16B adapter requires model_type=deepseek, 64 routed, 2 shared, top-6")
        experts, shared = 64, 2
    elif family == "phimoe":
        if (model.get("model_type") != "phimoe" or model.get("num_local_experts") != 16
                or model.get("num_experts_per_tok") != 2):
            raise ValueError("Phi-3.5-MoE requires 16 local experts and SparseMixer top-2")
        experts, shared = 16, 0
    elif family == "qwen2_moe":
        if (model.get("model_type") != "qwen2_moe" or model.get("num_experts") != 60
                or model.get("num_experts_per_tok") != 4
                or model.get("shared_expert_intermediate_size", 0) <= 0):
            raise ValueError("Qwen1.5-MoE-A2.7B requires 60 routed experts, top-4 and a shared expert")
        experts, shared = 60, 1
    else:
        raise ValueError(f"Unsupported model_family: {family}")
    indices = moe_layer_indices(model)
    return {"model_family": family, "num_experts": experts, "green_experts": experts // 2,
            "shared_experts": shared, "shared_experts_policy": (
                "native_sigmoid_gate_unmodified" if family == "qwen2_moe" else "always_on_unmodified"),
            "experts_per_token": model["num_experts_per_tok"],
            "layers": model["num_hidden_layers"], "moe_layers": len(indices),
            "moe_decoder_layer_indices": indices}
