"""MetalOCR — Offline OCR for embossed/engraved circular text on metal components.

Usage:
    # Simple one-shot
    from metalocr import read_part_number
    result = read_part_number("image.bmp")
    print(result.text)        # "9 C 25 K10A H1382 JL3W-4851-BB"
    print(result.confidence)  # 0.87

    # Repeated use (model loaded once)
    from metalocr import MetalOCR
    ocr = MetalOCR(device="gpu")
    for path in image_files:
        result = ocr.read(path)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from metalocr.config import MetalOCRConfig, load_config
from metalocr.models import OCRResult
from metalocr.pipeline.orchestrator import OCRPipeline

__version__ = "0.1.0"


def read_part_number(
    image_path: str | Path,
    *,
    config_path: Optional[str | Path] = None,
    device: str = "cpu",
    save_debug: Optional[str | Path] = None,
) -> OCRResult:
    """Read a part number from a metal component image.

    Convenience function that creates a pipeline, runs it once,
    and returns the result.

    Args:
        image_path: Path to the image file (BMP, PNG, JPG).
        config_path: Optional path to a YAML config file.
        device: "cpu" or "gpu".
        save_debug: Optional directory to save debug images.

    Returns:
        OCRResult with the extracted text and metadata.
    """
    config = load_config(config_path)
    if device.lower() == "gpu":
        config.ocr.paddle.use_gpu = True

    pipeline = OCRPipeline(config=config)
    return pipeline.process(image_path, save_debug=save_debug)


class MetalOCR:
    """Reusable OCR reader for metal component part numbers.

    Keeps the OCR model loaded in memory for repeated use.

    Args:
        config_path: Optional path to a YAML config file.
        device: "cpu" or "gpu".
        config: Optional pre-built config object (overrides config_path).
    """

    def __init__(
        self,
        *,
        config_path: Optional[str | Path] = None,
        device: str = "cpu",
        config: Optional[MetalOCRConfig] = None,
    ) -> None:
        self._config = config or load_config(config_path)
        if device.lower() == "gpu":
            self._config.ocr.paddle.use_gpu = True
        self._pipeline = OCRPipeline(config=self._config)

    def read(
        self,
        image_path: str | Path,
        *,
        save_debug: Optional[str | Path] = None,
    ) -> OCRResult:
        """Read a part number from an image.

        Args:
            image_path: Path to the image file.
            save_debug: Optional directory to save debug images.

        Returns:
            OCRResult with the extracted text and metadata.
        """
        return self._pipeline.process(image_path, save_debug=save_debug)


__all__ = ["read_part_number", "MetalOCR", "OCRResult", "__version__"]
