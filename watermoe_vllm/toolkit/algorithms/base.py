"""Small, backend-independent watermark extension interface.

Detection always scores the continuation, using the supplied prompt only as
context. A detector never fits a threshold. Higher scores mean stronger evidence;
threshold fitting belongs to ``toolkit.calibration``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import copy
from dataclasses import dataclass, field
import hashlib
import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class DetectionRequirements:
    """Algorithm-owned evidence needs; the runner does not inspect its name.

    Saved prompt context is common to all algorithms, including model-free
    methods. These options only select additional detector-side computation.
    """

    evidence_modes: tuple[str, ...] = ()
    spike_entropies: bool = False
    sentence_sampling: bool = False

    def __post_init__(self):
        modes = tuple(self.evidence_modes)
        if any(mode not in ("clean", "watermarked") for mode in modes) or len(set(modes)) != len(modes):
            raise ValueError("Detection evidence_modes must be unique clean/watermarked modes")
        if self.spike_entropies and "clean" not in modes:
            raise ValueError("Spike entropy evidence requires the clean detector pass")
        object.__setattr__(self, "evidence_modes", modes)


@dataclass
class DetectionResult:
    score: float | None
    num_scored: int
    details: dict = field(default_factory=dict)
    available: bool = True

    def as_dict(self):
        return {"score": self.score, "num_scored": self.num_scored,
                "details": self.details, "available": self.available}


class BaseWatermark(ABC):
    """Subclass this class, implement generation/detection, and register a name.

    ``apply_logits`` handles one request and must not modify its input tensor or
    depend on other requests. The complete prompt and continuation make callbacks
    reproducible under vLLM batching and speculative rollback. Asset loading must
    be lazy so configuration/fingerprint operations do not download models.
    """

    name = "base"
    kind = "token"
    requires_greedy_sampling = False
    defaults: dict = {}
    implementation_version = 1

    def __init__(self, config=None, *, tokenizer=None, model=None, device="cpu"):
        if config is not None and not isinstance(config, dict):
            raise TypeError("Watermark config must be a dictionary")
        self.config = copy.deepcopy(self.defaults)
        self.config.update(copy.deepcopy(config or {}))
        self.tokenizer, self.model, self.device = tokenizer, model, device

    @property
    def detection_requirements(self) -> DetectionRequirements:
        return DetectionRequirements()

    @property
    def requires_model_for_detection(self) -> bool:
        requirements = self.detection_requirements
        return bool(requirements.evidence_modes or requirements.sentence_sampling)

    @property
    def fingerprint(self):
        payload = {"name": self.name, "implementation_version": self.implementation_version,
                   "config": self.config}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                            allow_nan=False, separators=(",", ":")).encode()).hexdigest()

    def vocab_size(self, logits=None):
        configured = self.config.get("vocab_size")
        if configured is not None:
            size = int(configured)
        elif self.tokenizer is not None:
            try:
                size = len(self.tokenizer)
            except (TypeError, AttributeError):
                size = int(self.tokenizer.vocab_size)
        elif logits is not None:
            size = int(logits.shape[-1])
        else:
            raise ValueError("Detection requires config.vocab_size or a tokenizer")
        if size < 2 or logits is not None and size > logits.shape[-1]:
            raise ValueError("Invalid watermark vocabulary size")
        return size

    @staticmethod
    def _positions(prompt_ids, generated_ids, prefix_length):
        context = [int(token) for token in prompt_ids]
        for index, token in enumerate(generated_ids):
            token = int(token)
            if len(context) >= prefix_length:
                yield index, context, token
            context = context + [token]

    @staticmethod
    def unavailable(reason, **details):
        return DetectionResult(None, 0, {"reason": reason, **details}, available=False)

    @abstractmethod
    def apply_logits(self, prompt_ids, generated_ids, logits: "torch.Tensor") -> "torch.Tensor":
        """Return watermarked logits for one sequence, preserving tensor shape."""

    @abstractmethod
    def detect(self, prompt_ids, generated_ids, *, text=None, token_entropies=None, **kwargs):
        """Return evidence; caller applies a separately calibrated threshold."""
