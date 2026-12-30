"""Teacher-forcing reference adapter using the existing keyed WaterMoE maps.

This adapter is for representation studies and reference sampling; native vLLM
uses the original model-specific adapters. Only known softmax top-k routers are
accepted. No unknown router is silently replaced with a softmax router.
"""
from __future__ import annotations

import types


class HFRoutingAdapter:
    def __init__(self, model, config):
        import torch
        from ...core import CoreConfig, ExpertRouter
        self.enabled = False
        self.previous = None
        self.handles = []
        self.gates = []
        core = CoreConfig(**{key: value for key, value in config.items()
                            if key in CoreConfig.__dataclass_fields__})
        model_type = getattr(model.config, "model_type", None)
        if model_type not in ("qwen3_moe", "qwen2_moe", "mixtral"):
            raise ValueError("HF routing reference supports qwen3_moe/qwen2_moe/mixtral; use native vLLM adapters for other WaterMoE families")
        for name, gate in model.named_modules():
            if not name.endswith((".mlp.gate", ".block_sparse_moe.gate")):
                continue
            weight = getattr(gate, "weight", None)
            if weight is None or weight.ndim != 2 or not weight.is_floating_point():
                raise ValueError(f"Unsupported or quantized router weight: {name}")
            ordinal = len(self.gates)
            router = ExpertRouter(weight.shape[0], core, device=weight.device, layer_idx=ordinal)
            original = gate.forward
            # transformers 5.6 returns logits, top-k weights, top-k indices from
            # its router; earlier releases return logits from a linear module.
            triple = gate.__class__.__name__ in ("Qwen3MoeTopKRouter", "Qwen2MoeTopKRouter", "MixtralTopKRouter")
            if not triple and type(gate) is not torch.nn.Linear:
                raise ValueError(f"Unknown routing contract: {type(gate).__name__}")

            def forward(module, hidden, _original=original, _router=router,
                        _triple=triple, _ordinal=ordinal):
                if not self.enabled:
                    return _original(hidden)
                raw = torch.nn.functional.linear(hidden.reshape(-1, hidden.shape[-1]), module.weight, getattr(module, "bias", None))
                biased, self.previous = _router.apply(raw, None if _ordinal == 0 else self.previous)
                if not _triple:
                    return biased.reshape(*hidden.shape[:-1], biased.shape[-1])
                probs = torch.softmax(biased.float(), dim=-1)
                values, indices = torch.topk(probs, module.top_k, dim=-1)
                # Mixtral always renormalizes; Qwen uses norm_topk_prob.
                if getattr(module, "norm_topk_prob", True):
                    values = values / values.sum(dim=-1, keepdim=True)
                return biased, values.to(biased.dtype), indices

            gate.forward = types.MethodType(forward, gate)
            self.gates.append((gate, original))
        if not self.gates:
            raise ValueError("No supported MoE gates were found")
        self.handles.append(model.register_forward_pre_hook(self._reset))

    def _reset(self, module, args):
        self.previous = None

    def close(self):
        for gate, original in self.gates:
            gate.forward = original
        for handle in self.handles:
            handle.remove()
