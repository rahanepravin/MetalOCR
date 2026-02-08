"""Polar-to-cartesian unwrapping of the annular text region.

Uses cv2.remap() with a custom mapping for precise control over
the annular region. Includes configurable angular overlap to handle
text at the seam boundary.
"""

from __future__ import annotations

import cv2
import numpy as np

from metalocr.config import PolarUnwrapConfig
from metalocr.exceptions import PolarUnwrapError
from metalocr.models import CircleParams


class PolarUnwrapper:
    """Unwrap an annular region into a rectangular strip."""

    def __init__(self, config: PolarUnwrapConfig | None = None) -> None:
        self._config = config or PolarUnwrapConfig()

    def unwrap(
        self,
        image: np.ndarray,
        circle: CircleParams,
    ) -> np.ndarray:
        """Unwrap the annular text region into a rectangular strip.

        The resulting image has the angular dimension along the x-axis
        (left to right = 0° to 360° + overlap) and the radial dimension
        along the y-axis (top = outer radius, bottom = inner radius).
        Text reads left-to-right in the unwrapped strip.

        Args:
            image: Source image (grayscale or BGR).
            circle: Circle parameters defining the text annulus.

        Returns:
            Rectangular strip image (height x width).

        Raises:
            PolarUnwrapError: If the unwrap produces an empty image.
        """
        cfg = self._config
        cx, cy = circle.center_x, circle.center_y
        r_inner = circle.inner_radius
        r_outer = circle.outer_radius

        if r_outer <= r_inner:
            raise PolarUnwrapError(
                f"Invalid radii: outer ({r_outer:.1f}) <= inner ({r_inner:.1f})"
            )

        # Total angular range including overlap
        overlap_rad = np.deg2rad(cfg.overlap_degrees)
        total_angle = 2 * np.pi + overlap_rad

        out_w = cfg.output_width
        out_h = cfg.output_height

        # Create mapping grids
        # x-axis → angle, y-axis → radius
        angles = np.linspace(0, total_angle, out_w, endpoint=False)
        radii = np.linspace(r_outer, r_inner, out_h)

        # Build source coordinate maps
        angle_grid, radius_grid = np.meshgrid(angles, radii)

        # Polar to cartesian: note we go clockwise from the top
        # to match natural reading direction after unwrapping
        map_x = (cx + radius_grid * np.cos(angle_grid)).astype(np.float32)
        map_y = (cy + radius_grid * np.sin(angle_grid)).astype(np.float32)

        # Perform remapping with bilinear interpolation
        unwrapped = cv2.remap(
            image,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        if unwrapped is None or unwrapped.size == 0:
            raise PolarUnwrapError("Polar unwrap produced an empty image")

        return unwrapped
