"""Circle detection for finding the central hub and text annulus boundaries.

Uses a multi-step approach:
1. Find the outer edge of the circular part via Hough circles.
2. Find the inner hub boundary via radial intensity profiling.
3. Output the text annulus inner/outer radii.
"""

from __future__ import annotations

import cv2
import numpy as np

from metalocr.config import GeometryConfig
from metalocr.exceptions import CircleDetectionError
from metalocr.models import CircleParams


class CircleDetector:
    """Detect the circular part's center and text annulus boundaries."""

    def __init__(self, config: GeometryConfig | None = None) -> None:
        self._config = config or GeometryConfig()

    # Max dimension for Hough circle detection (downscale large images)
    _HOUGH_MAX_DIM = 800

    def detect(self, gray: np.ndarray) -> CircleParams:
        """Detect the part center and text ring boundaries.

        Args:
            gray: Grayscale preprocessed image (uint8).

        Returns:
            CircleParams with center and inner/outer radii of the text ring.

        Raises:
            CircleDetectionError: If no suitable circle is found.
        """
        h, w = gray.shape[:2]
        cfg = self._config.circle_detection

        # Downscale for faster Hough circle detection
        scale = 1.0
        if max(h, w) > self._HOUGH_MAX_DIM:
            scale = self._HOUGH_MAX_DIM / max(h, w)
            small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        else:
            small = gray

        blurred = cv2.GaussianBlur(small, (9, 9), 2)

        # Step 1: Find the outer edge of the circular part (largest circle)
        sh, sw = small.shape[:2]
        cx, cy, r_outer = self._find_outer_circle(blurred, sh, sw, cfg)

        # Scale coordinates back to original resolution
        cx /= scale
        cy /= scale
        r_outer /= scale

        # Step 2: Radial intensity profiling on full-res image
        inner_r, outer_r = self._find_text_annulus(gray, cx, cy, r_outer)

        return CircleParams(
            center_x=cx,
            center_y=cy,
            inner_radius=inner_r,
            outer_radius=outer_r,
        )

    def _find_outer_circle(
        self, blurred: np.ndarray, h: int, w: int, cfg: object
    ) -> tuple[float, float, float]:
        """Find the outer edge of the circular part."""
        # Try progressively more lenient parameters
        for dp in [1.2, 1.5, 2.0]:
            for param2 in [40, 30, 20]:
                circles = cv2.HoughCircles(
                    blurred,
                    cv2.HOUGH_GRADIENT,
                    dp=dp,
                    minDist=max(h, w) // 3,
                    param1=80,
                    param2=param2,
                    minRadius=min(h, w) // 8,
                    maxRadius=min(h, w) // 2,
                )
                if circles is not None:
                    # Pick the circle closest to the image center
                    img_cx, img_cy = w / 2, h / 2
                    best = min(
                        circles[0],
                        key=lambda c: (c[0] - img_cx) ** 2 + (c[1] - img_cy) ** 2,
                    )
                    return float(best[0]), float(best[1]), float(best[2])

        # Fallback: assume the part is centered in the image
        cx, cy = w / 2, h / 2
        r = min(h, w) * 0.35
        return cx, cy, r

    def _find_text_annulus(
        self,
        gray: np.ndarray,
        cx: float,
        cy: float,
        r_outer: float,
    ) -> tuple[float, float]:
        """Find inner and outer radii of the text ring via radial profiling.

        Analyzes the radial intensity profile from the center outward,
        looking for the high-contrast transition zones that mark the
        inner hub boundary and the outer edge of the text ring.
        """
        cfg = self._config.radial_profile
        num_rays = cfg.num_rays
        angles = np.linspace(0, 2 * np.pi, num_rays, endpoint=False)

        max_r = int(r_outer * 1.1)
        h, w = gray.shape[:2]
        max_r = min(max_r, int(min(cx, cy, w - cx, h - cy)) - 1)

        radii = np.arange(0, max_r)
        if len(radii) == 0:
            raise CircleDetectionError("Image too small for radial profiling")

        # Compute mean intensity and variance at each radius
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)
        profile = np.zeros(len(radii))
        variance = np.zeros(len(radii))

        for ri, r in enumerate(radii):
            if r == 0:
                profile[ri] = float(gray[int(cy), int(cx)])
                continue
            xs = np.clip(cx + r * cos_a, 0, w - 1).astype(int)
            ys = np.clip(cy + r * sin_a, 0, h - 1).astype(int)
            vals = gray[ys, xs].astype(float)
            profile[ri] = vals.mean()
            variance[ri] = vals.std()

        # Smooth the profiles
        kernel_size = max(5, len(radii) // 50)
        if kernel_size % 2 == 0:
            kernel_size += 1
        smooth_var = np.convolve(
            variance, np.ones(kernel_size) / kernel_size, mode="same"
        )
        smooth_prof = np.convolve(
            profile, np.ones(kernel_size) / kernel_size, mode="same"
        )

        # Find the gradient of the mean profile (large drops = ring edges)
        gradient = np.gradient(smooth_prof)

        # Inner boundary: first large intensity drop from center outward
        # This is where the hub meets the text ring groove
        inner_r = self._find_inner_boundary(gradient, smooth_var, radii, r_outer)

        # Outer boundary: large intensity drop at the outer edge
        outer_r = self._find_outer_boundary(gradient, smooth_var, radii, r_outer)

        # Sanity checks
        margin = self._config.polar_unwrap.radial_margin
        ring_width = outer_r - inner_r
        if ring_width < 20:
            # Fallback to fixed ratios
            inner_r = r_outer * 0.42
            outer_r = r_outer * 0.92

        # Add margins to avoid edge artifacts
        inner_r = inner_r + ring_width * margin
        outer_r = outer_r - ring_width * margin * 0.5

        return float(inner_r), float(outer_r)

    def _find_inner_boundary(
        self,
        gradient: np.ndarray,
        variance: np.ndarray,
        radii: np.ndarray,
        r_outer: float,
    ) -> float:
        """Find the inner edge of the text ring (hub/groove boundary)."""
        # Look for the first major intensity drop in the inner 60% of the part
        search_end = int(r_outer * 0.6)
        search_start = int(r_outer * 0.1)

        if search_end <= search_start or search_end >= len(gradient):
            return r_outer * 0.42

        region = gradient[search_start:search_end]
        var_region = variance[search_start:search_end]

        # Find the radius with the steepest negative gradient (intensity drop)
        # combined with high variance (edge region)
        score = -region * (var_region + 1)
        peak_idx = np.argmax(score)

        # The inner boundary is just past this drop
        inner_r = radii[search_start + peak_idx]

        # Refine: move outward past the high-variance transition zone
        for r_idx in range(search_start + peak_idx, search_end):
            if variance[r_idx] < np.median(variance[search_start:search_end]):
                inner_r = radii[r_idx]
                break

        return float(inner_r)

    def _find_outer_boundary(
        self,
        gradient: np.ndarray,
        variance: np.ndarray,
        radii: np.ndarray,
        r_outer: float,
    ) -> float:
        """Find the outer edge of the text ring."""
        # Look for a major intensity drop in the outer region
        search_start = int(r_outer * 0.7)
        search_end = min(int(r_outer * 1.05), len(gradient) - 1)

        if search_end <= search_start:
            return r_outer * 0.92

        region = gradient[search_start:search_end]
        var_region = variance[search_start:search_end]

        # Find the steepest negative gradient
        score = -region * (var_region + 1)
        peak_idx = np.argmax(score)

        outer_r = radii[search_start + peak_idx]

        return float(outer_r)
