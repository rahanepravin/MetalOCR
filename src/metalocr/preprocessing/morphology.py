"""Morphological operations step."""

from __future__ import annotations

import cv2
import numpy as np

from metalocr.preprocessing.base import PreprocessingStep

_OPS = {
    "close": cv2.MORPH_CLOSE,
    "open": cv2.MORPH_OPEN,
    "dilate": cv2.MORPH_DILATE,
    "erode": cv2.MORPH_ERODE,
}


class MorphologyStep(PreprocessingStep):
    """Apply a morphological operation (close, open, dilate, erode)."""

    def __init__(self, operation: str = "close", kernel_size: int = 2) -> None:
        if operation not in _OPS:
            raise ValueError(f"Unknown morphology operation '{operation}'. Use: {list(_OPS.keys())}")
        self._op = _OPS[operation]
        self._kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (kernel_size, kernel_size)
        )

    def process(self, image: np.ndarray) -> np.ndarray:
        return cv2.morphologyEx(image, self._op, self._kernel)
