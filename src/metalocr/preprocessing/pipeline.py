"""Preprocessing pipeline that chains multiple steps."""

from __future__ import annotations

import numpy as np

from metalocr.preprocessing.base import PreprocessingStep


class PreprocessingPipeline:
    """Chains multiple PreprocessingStep instances in order."""

    def __init__(self, steps: list[PreprocessingStep] | None = None) -> None:
        self._steps: list[PreprocessingStep] = steps or []

    def add(self, step: PreprocessingStep) -> PreprocessingPipeline:
        """Add a step to the pipeline. Returns self for chaining."""
        self._steps.append(step)
        return self

    def process(
        self, image: np.ndarray, debug: dict[str, np.ndarray] | None = None
    ) -> np.ndarray:
        """Run all steps in sequence.

        Args:
            image: Input image.
            debug: Optional dict to collect intermediate images.

        Returns:
            Final processed image.
        """
        result = image
        for step in self._steps:
            result = step.process(result)
            if debug is not None:
                debug[f"preproc_{step.name}"] = result.copy()
        return result
