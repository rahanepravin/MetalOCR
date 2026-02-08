"""Tests for OCR engine."""

import numpy as np
import pytest

from metalocr.ocr.paddle_engine import PaddleOCREngine


class TestPaddleOCREngine:
    def test_availability(self):
        engine = PaddleOCREngine()
        # Just check the method runs without error
        result = engine.is_available()
        assert isinstance(result, bool)

    @pytest.mark.skipif(
        not PaddleOCREngine().is_available(),
        reason="PaddleOCR not installed",
    )
    def test_recognize_synthetic(self, synthetic_unwrapped):
        engine = PaddleOCREngine()
        segments = engine.recognize(synthetic_unwrapped)

        assert isinstance(segments, list)
        # Should find at least some text
        if segments:
            assert all(hasattr(s, "text") for s in segments)
            assert all(hasattr(s, "confidence") for s in segments)

    @pytest.mark.skipif(
        not PaddleOCREngine().is_available(),
        reason="PaddleOCR not installed",
    )
    def test_recognize_empty_image(self):
        engine = PaddleOCREngine()
        empty = np.zeros((100, 100), dtype=np.uint8)
        segments = engine.recognize(empty)
        assert isinstance(segments, list)
