"""Image loading and validation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from metalocr.exceptions import ImageLoadError

_SUPPORTED_EXTENSIONS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def load_image(path: str | Path) -> np.ndarray:
    """Load an image file and return it as a BGR numpy array.

    Uses Pillow for initial loading (better BMP support) and converts
    to OpenCV BGR format for downstream processing.

    Args:
        path: Path to the image file.

    Returns:
        numpy array in BGR uint8 format.

    Raises:
        ImageLoadError: If the file doesn't exist, has an unsupported
            extension, or cannot be decoded.
    """
    path = Path(path)

    if not path.exists():
        raise ImageLoadError(f"Image file not found: {path}")

    if path.suffix.lower() not in _SUPPORTED_EXTENSIONS:
        raise ImageLoadError(
            f"Unsupported image format '{path.suffix}'. "
            f"Supported: {', '.join(sorted(_SUPPORTED_EXTENSIONS))}"
        )

    try:
        pil_image = Image.open(path)
        pil_image.load()  # Force full decode
    except Exception as e:
        raise ImageLoadError(f"Failed to decode image {path}: {e}") from e

    # Convert to RGB numpy array, then to BGR for OpenCV
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")

    rgb_array = np.array(pil_image, dtype=np.uint8)
    bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)

    if bgr_array.size == 0:
        raise ImageLoadError(f"Image {path} decoded to an empty array")

    return bgr_array
