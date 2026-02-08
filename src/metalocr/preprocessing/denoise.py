"""Denoising steps: Gaussian blur and bilateral filter."""

from __future__ import annotations

import cv2
import numpy as np

from metalocr.preprocessing.base import PreprocessingStep


class GaussianBlurStep(PreprocessingStep):
    """Apply Gaussian blur for noise reduction."""

    def __init__(self, kernel_size: int = 3) -> None:
        # Ensure odd kernel size
        self._ksize = kernel_size if kernel_size % 2 == 1 else kernel_size + 1

    def process(self, image: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(image, (self._ksize, self._ksize), 0)


class BilateralFilterStep(PreprocessingStep):
    """Apply bilateral filter — smooths while preserving edges."""

    def __init__(
        self, d: int = 9, sigma_color: float = 75, sigma_space: float = 75
    ) -> None:
        self._d = d
        self._sigma_color = sigma_color
        self._sigma_space = sigma_space

    def process(self, image: np.ndarray) -> np.ndarray:
        return cv2.bilateralFilter(
            image, self._d, self._sigma_color, self._sigma_space
        )
