"""Named worker RPCs for WaterMoE, without serializing Python callbacks.

vLLM resolves ``watermoe_vllm.worker_extension.WaterMoEWorkerExtension``
inside each worker and mixes this class into its existing worker class.
Keep initialization in vLLM and imports lazy so the driver can import this
module without importing torch, vLLM, or creating a CUDA context.
"""
from __future__ import annotations

import hashlib


def _routing_status(model):
    """Describe installed gates without depending on an experiment runner."""
    maps = []
    for name, gate in model.named_modules():
        if gate.__class__.__name__ in ("WaterMoEGate", "WaterMoEDeepseekGate", "WaterMoERoutedGate"):
            table = gate._watermoe_router.expert_map.detach().cpu().contiguous()
            maps.append({"gate": name, "shape": list(table.shape),
                         "sha256": hashlib.sha256(table.numpy().tobytes()).hexdigest()})
    return {"model_class": model.__class__.__name__, "adapted_gates": len(maps), "maps": maps}


class WaterMoEWorkerExtension:
    """Additional methods invoked through ``LLM.collective_rpc(name)``."""

    def watermoe_routing_status(self):
        getter = getattr(self, "get_model", None)
        if not callable(getter):
            getter = getattr(getattr(self, "model_runner", None), "get_model", None)
        if not callable(getter):
            raise RuntimeError("WaterMoE worker has no get_model method")
        return _routing_status(getter())

    def watermoe_install_audit(self):
        from .engine_audit import _install_on_worker

        return _install_on_worker(self)

    def watermoe_capture_audit(self):
        from .engine_audit import _capture_on_worker

        return _capture_on_worker(self)
