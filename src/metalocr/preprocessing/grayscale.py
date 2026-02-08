"""Grayscale conversion step."""

from __future__ import annotations

import cv2
import numpy as np

from metalocr.preprocessing.base import PreprocessingStep


class GrayscaleStep(PreprocessingStep):
    """Convert a BGR image to grayscale. No-op if already single-channel."""

    def process(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 2:
            return image
        if image.shape[2] == 1:
            return image[:, :, 0]
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
