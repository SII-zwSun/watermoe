"""vLLM V1 request-isolated watermark processor (non-speculative path)."""
from __future__ import annotations

from vllm.v1.sample.logits_processor import AdapterLogitsProcessor


class ToolkitLogitsProcessor(AdapterLogitsProcessor):
    def __init__(self, vllm_config, device, is_pin_memory):
        super().__init__(vllm_config, device, is_pin_memory)
        self.device = device
        self.tokenizers = {}

    def is_argmax_invariant(self):
        return False

    @classmethod
    def validate_params(cls, params):
        options = (params.extra_args or {}).get("watermoe_toolkit")
        if options is not None and set(options) != {"name", "config", "deployment"}:
            raise ValueError("watermoe_toolkit requires name/config/deployment")

    def new_req_logits_processor(self, params):
        options = (params.extra_args or {}).get("watermoe_toolkit")
        if options is None:
            return None
        self.validate_params(params)
        from ..algorithms.registry import create_watermark
        from ..tokenization import load_tokenizer
        from ..config import fingerprint
        key = fingerprint(options["deployment"])
        if key not in self.tokenizers:
            self.tokenizers[key] = load_tokenizer(options["deployment"])
        algorithm = create_watermark(options["name"], options["config"],
            tokenizer=self.tokenizers[key], device=str(self.device))
        if algorithm.kind != "token":
            raise ValueError("Only token algorithms can run in a logits processor")

        def apply(prompt_ids, output_ids, logits):
            return algorithm.apply_logits(prompt_ids, output_ids, logits)

        return apply
