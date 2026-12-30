"""Watermark interface and lazy factory."""
from .base import BaseWatermark, DetectionRequirements, DetectionResult
from .registry import canonical_name, create_watermark, list_algorithms

__all__ = ["BaseWatermark", "DetectionRequirements", "DetectionResult", "canonical_name", "create_watermark", "list_algorithms"]
