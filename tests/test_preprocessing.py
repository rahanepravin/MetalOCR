"""Tests for preprocessing steps and pipeline."""

import numpy as np
import pytest

from metalocr.preprocessing.base import PreprocessingStep
from metalocr.preprocessing.contrast import CLAHEStep
from metalocr.preprocessing.denoise import BilateralFilterStep, GaussianBlurStep
from metalocr.preprocessing.grayscale import GrayscaleStep
from metalocr.preprocessing.morphology import MorphologyStep
from metalocr.preprocessing.normalize import InversionCheckStep, NormalizeStep
from metalocr.preprocessing.pipeline import PreprocessingPipeline
from metalocr.preprocessing.sharpen import UnsharpMaskStep
from metalocr.preprocessing.threshold import AdaptiveThresholdStep


@pytest.fixture
def gray_image():
    """Simple 100x100 grayscale test image."""
    return np.random.randint(50, 200, (100, 100), dtype=np.uint8)


@pytest.fixture
def bgr_image():
    """Simple 100x100 BGR test image."""
    return np.random.randint(50, 200, (100, 100, 3), dtype=np.uint8)


class TestGrayscaleStep:
    def test_bgr_to_gray(self, bgr_image):
        step = GrayscaleStep()
        result = step.process(bgr_image)
        assert len(result.shape) == 2

    def test_gray_passthrough(self, gray_image):
        step = GrayscaleStep()
        result = step.process(gray_image)
        assert np.array_equal(result, gray_image)


class TestCLAHEStep:
    def test_output_shape(self, gray_image):
        step = CLAHEStep(clip_limit=2.0)
        result = step.process(gray_image)
        assert result.shape == gray_image.shape
        assert result.dtype == np.uint8


class TestGaussianBlurStep:
    def test_smoothing(self, gray_image):
        step = GaussianBlurStep(kernel_size=5)
        result = step.process(gray_image)
        assert result.shape == gray_image.shape
        # Blurred image should have lower variance
        assert result.std() <= gray_image.std()

    def test_even_kernel_corrected(self):
        step = GaussianBlurStep(kernel_size=4)
        assert step._ksize == 5


class TestBilateralFilterStep:
    def test_output_shape(self, gray_image):
        step = BilateralFilterStep()
        result = step.process(gray_image)
        assert result.shape == gray_image.shape


class TestUnsharpMaskStep:
    def test_output_range(self, gray_image):
        step = UnsharpMaskStep(amount=1.5)
        result = step.process(gray_image)
        assert result.min() >= 0
        assert result.max() <= 255


class TestAdaptiveThresholdStep:
    def test_binary_output(self, gray_image):
        step = AdaptiveThresholdStep()
        result = step.process(gray_image)
        unique = np.unique(result)
        assert all(v in [0, 255] for v in unique)


class TestMorphologyStep:
    def test_close(self, gray_image):
        step = MorphologyStep(operation="close", kernel_size=3)
        result = step.process(gray_image)
        assert result.shape == gray_image.shape

    def test_invalid_operation(self):
        with pytest.raises(ValueError):
            MorphologyStep(operation="invalid")


class TestNormalizeStep:
    def test_full_range(self):
        img = np.array([[10, 100], [50, 200]], dtype=np.uint8)
        step = NormalizeStep()
        result = step.process(img)
        assert result.min() == 0
        assert result.max() == 255


class TestInversionCheckStep:
    def test_dark_image_inverted(self):
        img = np.full((50, 50), 40, dtype=np.uint8)
        step = InversionCheckStep()
        result = step.process(img)
        assert result.mean() > 128

    def test_light_image_unchanged(self):
        img = np.full((50, 50), 200, dtype=np.uint8)
        step = InversionCheckStep()
        result = step.process(img)
        assert np.array_equal(result, img)


class TestPreprocessingPipeline:
    def test_chain(self, bgr_image):
        pipeline = PreprocessingPipeline([
            GrayscaleStep(),
            CLAHEStep(),
        ])
        result = pipeline.process(bgr_image)
        assert len(result.shape) == 2

    def test_debug_collection(self, bgr_image):
        pipeline = PreprocessingPipeline([
            GrayscaleStep(),
            CLAHEStep(),
        ])
        debug = {}
        pipeline.process(bgr_image, debug=debug)
        assert "preproc_GrayscaleStep" in debug
        assert "preproc_CLAHEStep" in debug

    def test_add_method(self, gray_image):
        pipeline = PreprocessingPipeline()
        pipeline.add(CLAHEStep()).add(GaussianBlurStep())
        result = pipeline.process(gray_image)
        assert result.shape == gray_image.shape
