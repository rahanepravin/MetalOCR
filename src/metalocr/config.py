"""Configuration loading and validation."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

from metalocr.exceptions import ConfigError


@dataclass
class PhaseAConfig:
    clahe_clip_limit: float = 2.0
    clahe_grid_size: int = 8
    blur_kernel_size: int = 3


@dataclass
class PhaseBConfig:
    clahe_clip_limit: float = 4.0
    clahe_grid_size: int = 8
    bilateral_d: int = 9
    bilateral_sigma_color: float = 75.0
    bilateral_sigma_space: float = 75.0
    sharpen_amount: float = 1.5
    sharpen_kernel_size: int = 3
    morph_kernel_size: int = 2
    morph_operation: str = "close"


@dataclass
class PreprocessingConfig:
    phase_a: PhaseAConfig = field(default_factory=PhaseAConfig)
    phase_b: PhaseBConfig = field(default_factory=PhaseBConfig)


@dataclass
class CircleDetectionConfig:
    dp: float = 1.2
    min_dist: int = 100
    param1: int = 100
    param2: int = 30
    min_radius: int = 30
    max_radius: int = 200


@dataclass
class PolarUnwrapConfig:
    output_width: int = 2500
    output_height: int = 120
    overlap_degrees: float = 30.0
    radial_margin: float = 0.1


@dataclass
class RadialProfileConfig:
    num_rays: int = 360
    intensity_threshold: float = 0.3


@dataclass
class GeometryConfig:
    circle_detection: CircleDetectionConfig = field(default_factory=CircleDetectionConfig)
    polar_unwrap: PolarUnwrapConfig = field(default_factory=PolarUnwrapConfig)
    radial_profile: RadialProfileConfig = field(default_factory=RadialProfileConfig)


@dataclass
class PaddleConfig:
    use_angle_cls: bool = True
    use_gpu: bool = False
    det_db_thresh: float = 0.3
    det_db_box_thresh: float = 0.5
    rec_batch_num: int = 1


@dataclass
class OCRConfig:
    engine: str = "paddle"
    language: str = "en"
    confidence_threshold: float = 0.3
    paddle: PaddleConfig = field(default_factory=PaddleConfig)


@dataclass
class PostprocessingConfig:
    char_corrections: dict[str, str] = field(default_factory=lambda: {
        "0": "O", "1": "I", "5": "S", "8": "B",
    })
    pattern: str = r"^\d+\s+[A-Z]\s+\d+\s+[A-Z]\d+[A-Z]\s+[A-Z]\d+\s+[A-Z0-9]+-\d+-[A-Z]+$"


@dataclass
class OutputConfig:
    format: str = "text"
    verbose: bool = False


@dataclass
class MetalOCRConfig:
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    postprocessing: PostprocessingConfig = field(default_factory=PostprocessingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


def _apply_dict(target: object, data: dict) -> None:
    """Recursively apply dictionary values onto a dataclass instance."""
    for key, value in data.items():
        if not hasattr(target, key):
            continue
        current = getattr(target, key)
        if isinstance(value, dict) and hasattr(current, "__dataclass_fields__"):
            _apply_dict(current, value)
        else:
            setattr(target, key, value)


def load_config(path: Optional[str | Path] = None) -> MetalOCRConfig:
    """Load configuration from a YAML file, falling back to defaults."""
    config = MetalOCRConfig()

    if path is None:
        # Look for config.yaml next to the package, then in cwd
        candidates = [
            Path(__file__).resolve().parent.parent.parent / "config.yaml",
            Path.cwd() / "config.yaml",
        ]
        for candidate in candidates:
            if candidate.exists():
                path = candidate
                break

    if path is not None:
        path = Path(path)
        if not path.exists():
            raise ConfigError(f"Config file not found: {path}")
        try:
            with open(path, "r") as f:
                data = yaml.safe_load(f) or {}
        except yaml.YAMLError as e:
            raise ConfigError(f"Invalid YAML in {path}: {e}") from e
        _apply_dict(config, data)

    # Environment variable overrides
    if os.environ.get("METALOCR_USE_GPU", "").lower() in ("1", "true", "yes"):
        config.ocr.paddle.use_gpu = True

    return config
