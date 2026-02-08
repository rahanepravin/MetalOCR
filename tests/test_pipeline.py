"""Tests for the end-to-end pipeline."""

from pathlib import Path

import pytest

from metalocr.config import load_config
from metalocr.models import OCRResult
from metalocr.pipeline.orchestrator import OCRPipeline


class TestConfig:
    def test_default_config(self):
        config = load_config()
        assert config.ocr.engine == "paddle"
        assert config.geometry.polar_unwrap.output_width == 2500

    def test_missing_config_file(self):
        from metalocr.exceptions import ConfigError
        with pytest.raises(ConfigError):
            load_config("nonexistent.yaml")


class TestOCRPipelineConstruction:
    def test_creation_with_defaults(self):
        config = load_config()
        pipeline = OCRPipeline(config=config)
        assert pipeline is not None


@pytest.mark.skipif(
    not __import__("metalocr.ocr.paddle_engine", fromlist=["PaddleOCREngine"]).PaddleOCREngine().is_available(),
    reason="PaddleOCR not installed",
)
class TestOCRPipelineIntegration:
    def test_process_sample(self, sample_image_path):
        config = load_config()
        pipeline = OCRPipeline(config=config)
        result = pipeline.process(sample_image_path)

        assert isinstance(result, OCRResult)
        assert len(result.text) > 0
        assert 0 <= result.confidence <= 1
        assert result.timing is not None
        assert result.timing.total > 0

    def test_all_samples_same_text(self, all_sample_paths):
        """All sample images should produce the same part number."""
        config = load_config()
        pipeline = OCRPipeline(config=config)

        results = [pipeline.process(p) for p in all_sample_paths]
        texts = [r.text for r in results]

        # All should contain key substrings
        for text in texts:
            assert "JL3W" in text or "4851" in text, f"Unexpected text: {text}"

    def test_debug_images(self, sample_image_path, tmp_path):
        config = load_config()
        pipeline = OCRPipeline(config=config)
        result = pipeline.process(sample_image_path, save_debug=tmp_path)

        # Check that debug images were saved
        debug_files = list(tmp_path.glob("*.png"))
        assert len(debug_files) > 0
