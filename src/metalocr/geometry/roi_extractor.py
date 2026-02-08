"""Region of interest extraction utilities."""

from __future__ import annotations

import cv2
import numpy as np

from metalocr.models import BoundingBox, CircleParams


class ROIExtractor:
    """Extract regions of interest from images."""

    @staticmethod
    def extract_annulus_mask(
        shape: tuple[int, int],
        circle: CircleParams,
    ) -> np.ndarray:
        """Create a binary mask for the annular text region.

        Args:
            shape: (height, width) of the output mask.
            circle: Circle parameters.

        Returns:
            Binary mask (uint8, 0 or 255).
        """
        mask = np.zeros(shape[:2], dtype=np.uint8)
        center = (int(circle.center_x), int(circle.center_y))
        cv2.circle(mask, center, int(circle.outer_radius), 255, -1)
        cv2.circle(mask, center, int(circle.inner_radius), 0, -1)
        return mask

    @staticmethod
    def crop_to_circle(
        image: np.ndarray,
        circle: CircleParams,
        margin: float = 0.1,
    ) -> tuple[np.ndarray, BoundingBox]:
        """Crop the image to a bounding box around the outer circle.

        Args:
            image: Source image.
            circle: Circle parameters.
            margin: Relative margin to add around the circle.

        Returns:
            Tuple of (cropped image, bounding box in original coords).
        """
        h, w = image.shape[:2]
        r = circle.outer_radius * (1 + margin)
        x1 = max(0, int(circle.center_x - r))
        y1 = max(0, int(circle.center_y - r))
        x2 = min(w, int(circle.center_x + r))
        y2 = min(h, int(circle.center_y + r))

        cropped = image[y1:y2, x1:x2].copy()
        bbox = BoundingBox(x=x1, y=y1, width=x2 - x1, height=y2 - y1)
        return cropped, bbox
