"""Tests for circle detection."""

import numpy as np
import pytest

from metalocr.geometry.circle_detector import CircleDetector
from metalocr.models import CircleParams


class TestCircleDetector:
    def test_synthetic_image(self, synthetic_circle_image):
        detector = CircleDetector()
        result = detector.detect(synthetic_circle_image)

        assert isinstance(result, CircleParams)
        # Center should be near (250, 250)
        assert abs(result.center_x - 250) < 50
        assert abs(result.center_y - 250) < 50
        # Should have reasonable radii
        assert result.inner_radius > 0
        assert result.outer_radius > result.inner_radius

    def test_real_image(self, sample_gray_image):
        """Test on a real sample image."""
        detector = CircleDetector()
        result = detector.detect(sample_gray_image)

        assert isinstance(result, CircleParams)
        # Center should be roughly in the middle of the image
        h, w = sample_gray_image.shape[:2]
        assert 0.2 * w < result.center_x < 0.8 * w
        assert 0.2 * h < result.center_y < 0.8 * h
        # Radii should be positive and ordered
        assert result.inner_radius > 0
        assert result.outer_radius > result.inner_radius
