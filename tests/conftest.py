"""Shared fixtures for MetalOCR tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

IMAGES_DIR = Path(__file__).resolve().parent.parent / "images"
SAMPLE_IMAGES = [IMAGES_DIR / f"{i}.bmp" for i in range(1, 5)]


@pytest.fixture
def sample_image_path() -> Path:
    """Path to the first sample image."""
    path = SAMPLE_IMAGES[0]
    if not path.exists():
        pytest.skip(f"Sample image not found: {path}")
    return path


@pytest.fixture
def all_sample_paths() -> list[Path]:
    """Paths to all sample images (skips if not found)."""
    paths = [p for p in SAMPLE_IMAGES if p.exists()]
    if not paths:
        pytest.skip("No sample images found")
    return paths


@pytest.fixture
def sample_bgr_image(sample_image_path: Path) -> np.ndarray:
    """Load the first sample image as BGR numpy array."""
    img = cv2.imread(str(sample_image_path))
    if img is None:
        pytest.skip(f"Could not load {sample_image_path}")
    return img


@pytest.fixture
def sample_gray_image(sample_bgr_image: np.ndarray) -> np.ndarray:
    """Grayscale version of the first sample image."""
    return cv2.cvtColor(sample_bgr_image, cv2.COLOR_BGR2GRAY)


@pytest.fixture
def synthetic_circle_image() -> np.ndarray:
    """Create a synthetic image with a bright center and text-like ring."""
    size = 500
    img = np.zeros((size, size), dtype=np.uint8)
    center = (250, 250)

    # Outer ring (bright)
    cv2.circle(img, center, 200, 220, -1)
    # Inner hub (bright)
    cv2.circle(img, center, 80, 240, -1)
    # Dark groove between hub and text ring
    cv2.circle(img, center, 90, 100, 3)
    # Add some "text" marks in the ring area
    for angle_deg in range(0, 360, 30):
        angle = np.deg2rad(angle_deg)
        r = 150
        x = int(center[0] + r * np.cos(angle))
        y = int(center[1] + r * np.sin(angle))
        cv2.putText(img, "A", (x - 5, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 50, 1)

    return img


@pytest.fixture
def synthetic_unwrapped() -> np.ndarray:
    """Create a synthetic unwrapped strip with text."""
    h, w = 120, 2500
    img = np.full((h, w), 220, dtype=np.uint8)

    # Add text-like dark regions
    texts = ["9", "C", "25", "K10A", "H1382", "JL3W-4851-BB"]
    x = 50
    for text in texts:
        cv2.putText(img, text, (x, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 30, 2)
        x += 350

    return img
