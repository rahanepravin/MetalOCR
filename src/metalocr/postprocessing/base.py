"""Abstract base class for post-processing steps."""

from __future__ import annotations

from abc import ABC, abstractmethod

from metalocr.models import TextSegment


class PostProcessor(ABC):
    """Abstract post-processing step."""

    @abstractmethod
    def process(self, segments: list[TextSegment]) -> list[TextSegment]:
        """Process a list of text segments.

        Args:
            segments: Input segments from OCR or previous post-processing.

        Returns:
            Processed segments.
        """
