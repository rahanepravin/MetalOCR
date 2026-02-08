"""Unsharp masking sharpening step."""

from __future__ import annotations

import cv2
import numpy as np

from metalocr.preprocessing.base import PreprocessingStep


class UnsharpMaskStep(PreprocessingStep):
    """Sharpen via unsharp masking: original + amount * (original - blurred)."""

    def __init__(self, amount: float = 1.5, kernel_size: int = 3) -> None:
        self._amount = amount
        self._ksize = kernel_size if kernel_size % 2 == 1 else kernel_size + 1

    def process(self, image: np.ndarray) -> np.ndarray:
        blurred = cv2.GaussianBlur(image, (self._ksize, self._ksize), 0)
        sharpened = cv2.addWeighted(
            image, 1.0 + self._amount, blurred, -self._amount, 0
        )
        return np.clip(sharpened, 0, 255).astype(np.uint8)
