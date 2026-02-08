"""Adaptive thresholding step."""

from __future__ import annotations

import cv2
import numpy as np

from metalocr.preprocessing.base import PreprocessingStep


class AdaptiveThresholdStep(PreprocessingStep):
    """Apply adaptive Gaussian thresholding for binarization."""

    def __init__(self, block_size: int = 11, c: int = 2) -> None:
        # Block size must be odd and > 1
        self._block_size = block_size if block_size % 2 == 1 else block_size + 1
        if self._block_size < 3:
            self._block_size = 3
        self._c = c

    def process(self, image: np.ndarray) -> np.ndarray:
        return cv2.adaptiveThreshold(
            image,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            self._block_size,
            self._c,
        )
