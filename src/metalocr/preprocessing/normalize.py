"""Intensity normalization and inversion check."""

from __future__ import annotations

import cv2
import numpy as np

from metalocr.preprocessing.base import PreprocessingStep


class NormalizeStep(PreprocessingStep):
    """Normalize intensity range to [0, 255]."""

    def process(self, image: np.ndarray) -> np.ndarray:
        return cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)


class InversionCheckStep(PreprocessingStep):
    """Ensure text is dark on light background (invert if needed).

    OCR engines generally expect dark text on a white/light background.
    If the mean intensity is below 128, the image is likely light-on-dark,
    so we invert it.
    """

    def process(self, image: np.ndarray) -> np.ndarray:
        if np.mean(image) < 128:
            return cv2.bitwise_not(image)
        return image
