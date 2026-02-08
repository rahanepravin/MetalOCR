"""Abstract base class for OCR engines."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from metalocr.models import TextSegment


class OCREngine(ABC):
    """Abstract OCR engine interface."""

    @abstractmethod
    def recognize(self, image: np.ndarray) -> list[TextSegment]:
        """Run OCR on an image and return recognized text segments.

        Args:
            image: Preprocessed image (grayscale or BGR, uint8).

        Returns:
            List of TextSegment results, ordered left-to-right.
        """

    @abstractmethod
    def is_available(self) -> bool:
        """Check if the engine's dependencies are available."""
