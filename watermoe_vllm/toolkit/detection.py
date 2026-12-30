"""One saved-prompt protocol for every watermark and inference backend.

Persist token IDs rather than generation-time embeddings or KV tensors. The
configured detector re-embeds the exact same IDs using its own weights/precision.
Only the continuation contributes observations to a detection statistic.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Any


@dataclass(frozen=True)
class DetectionContext:
    prompt_token_ids: tuple[int, ...]
    generated_token_ids: tuple[int, ...]
    text: str | None = None

    def __post_init__(self):
        for name in ("prompt_token_ids", "generated_token_ids"):
            values = getattr(self, name)
            if not isinstance(values, (list, tuple)) or any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in values
            ):
                raise ValueError(f"{name} must contain saved nonnegative integer token IDs")
            object.__setattr__(self, name, tuple(values))
        if not self.prompt_token_ids:
            raise ValueError("Detection requires the complete saved prompt_token_ids for every algorithm")
        if self.text is not None and not isinstance(self.text, str):
            raise ValueError("Detection text must be a string or null")

    @classmethod
    def from_record(cls, row: Mapping[str, Any]) -> "DetectionContext":
        return cls(row.get("prompt_token_ids"), row.get("generated_token_ids"), row.get("text"))

    @property
    def prompt_ids(self) -> list[int]:
        return list(self.prompt_token_ids)

    @property
    def generated_ids(self) -> list[int]:
        return list(self.generated_token_ids)

    @property
    def input_ids(self) -> list[int]:
        return list(self.prompt_token_ids + self.generated_token_ids)

    @property
    def prompt_length(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def prediction_slice(self) -> slice:
        """Causal LM logits predicting generated tokens, including the first."""
        start = self.prompt_length - 1
        return slice(start, start + len(self.generated_token_ids))


PROMPT_CONTEXT_PROTOCOL = {
    "input": "complete saved prompt_token_ids + generated_token_ids",
    "embeddings": "recomputed by the configured detector model",
    "score_scope": "generated_tokens_only",
}
