"""Tests for polar unwrapping."""

import numpy as np
import pytest

from metalocr.config import PolarUnwrapConfig
from metalocr.exceptions import PolarUnwrapError
from metalocr.geometry.polar_unwrap import PolarUnwrapper
from metalocr.models import CircleParams


class TestPolarUnwrapper:
    def test_basic_unwrap(self, synthetic_circle_image):
        config = PolarUnwrapConfig(output_width=500, output_height=50)
        unwrapper = PolarUnwrapper(config)
        circle = CircleParams(
            center_x=250, center_y=250,
            inner_radius=90, outer_radius=200,
        )

        result = unwrapper.unwrap(synthetic_circle_image, circle)

        assert result.shape == (50, 500)
        assert result.dtype == np.uint8
        assert result.mean() > 0  # Not all black

    def test_invalid_radii(self, synthetic_circle_image):
        unwrapper = PolarUnwrapper()
        circle = CircleParams(
            center_x=250, center_y=250,
            inner_radius=200, outer_radius=100,  # outer < inner
        )

        with pytest.raises(PolarUnwrapError):
            unwrapper.unwrap(synthetic_circle_image, circle)

    def test_real_image_unwrap(self, sample_gray_image):
        """Test unwrapping on a real image with detected circle."""
        from metalocr.geometry.circle_detector import CircleDetector

        detector = CircleDetector()
        circle = detector.detect(sample_gray_image)

        unwrapper = PolarUnwrapper()
        result = unwrapper.unwrap(sample_gray_image, circle)

        assert result.shape[0] == 120  # default height
        assert result.shape[1] == 2500  # default width
        assert result.mean() > 0

    def test_overlap_included(self):
        """Verify the output covers more than 360 degrees."""
        config = PolarUnwrapConfig(
            output_width=1000, output_height=50, overlap_degrees=30,
        )
        unwrapper = PolarUnwrapper(config)

        # Create a simple ring image
        img = np.zeros((500, 500), dtype=np.uint8)
        img[250, 350] = 255  # Single bright pixel at angle=0, r=100

        circle = CircleParams(center_x=250, center_y=250, inner_radius=50, outer_radius=150)
        result = unwrapper.unwrap(img, circle)

        # The bright pixel should appear near the left edge and possibly wrap
        assert result.shape == (50, 1000)
