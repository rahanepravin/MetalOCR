"""CLAHE adaptive contrast enhancement step."""

from __future__ import annotations

import cv2
import numpy as np

from metalocr.preprocessing.base import PreprocessingStep


class CLAHEStep(PreprocessingStep):
    """Apply Contrast Limited Adaptive Histogram Equalization."""

    def __init__(self, clip_limit: float = 2.0, grid_size: int = 8) -> None:
        self._clip_limit = clip_limit
        self._grid_size = grid_size

    def process(self, image: np.ndarray) -> np.ndarray:
        clahe = cv2.createCLAHE(
            clipLimit=self._clip_limit,
            tileGridSize=(self._grid_size, self._grid_size),
        )
        return clahe.apply(image)
