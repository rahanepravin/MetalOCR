"""Data transfer objects for MetalOCR."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned bounding box."""
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class CircleParams:
    """Parameters describing the detected circle and text annulus."""
    center_x: float
    center_y: float
    inner_radius: float
    outer_radius: float


@dataclass(frozen=True)
class TextSegment:
    """A single recognized text segment from the OCR engine."""
    text: str
    confidence: float
    bbox: Optional[BoundingBox] = None
    angle_start: Optional[float] = None
    angle_end: Optional[float] = None


@dataclass(frozen=True)
class TimingInfo:
    """Timing breakdown for pipeline stages (seconds)."""
    total: float = 0.0
    image_load: float = 0.0
    preprocess_a: float = 0.0
    circle_detect: float = 0.0
    polar_unwrap: float = 0.0
    preprocess_b: float = 0.0
    ocr: float = 0.0
    postprocess: float = 0.0


@dataclass(frozen=True)
class OCRResult:
    """Final output of the OCR pipeline."""
    text: str
    confidence: float
    segments: list[TextSegment] = field(default_factory=list)
    pattern_matched: bool = False
    circle: Optional[CircleParams] = None
    timing: Optional[TimingInfo] = None
    debug_images: dict[str, object] = field(default_factory=dict)
