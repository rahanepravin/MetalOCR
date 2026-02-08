"""Abstract base class for preprocessing steps."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class PreprocessingStep(ABC):
    """A single image preprocessing step."""

    @property
    def name(self) -> str:
        return self.__class__.__name__

    @abstractmethod
    def process(self, image: np.ndarray) -> np.ndarray:
        """Apply this preprocessing step to an image.

        Args:
            image: Input image (grayscale or BGR uint8).

        Returns:
            Processed image.
        """
