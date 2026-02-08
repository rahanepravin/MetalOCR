"""Factory for creating OCR engine instances."""

from __future__ import annotations

from metalocr.config import OCRConfig
from metalocr.exceptions import OCREngineError
from metalocr.ocr.base import OCREngine
from metalocr.ocr.paddle_engine import PaddleOCREngine

_ENGINES = {
    "paddle": PaddleOCREngine,
}


def create_engine(config: OCRConfig | None = None) -> OCREngine:
    """Create an OCR engine based on configuration.

    Args:
        config: OCR configuration. Defaults to PaddleOCR.

    Returns:
        An initialized OCREngine instance.

    Raises:
        OCREngineError: If the requested engine is unknown or unavailable.
    """
    config = config or OCRConfig()
    engine_name = config.engine.lower()

    if engine_name not in _ENGINES:
        raise OCREngineError(
            f"Unknown OCR engine '{engine_name}'. "
            f"Available: {', '.join(_ENGINES.keys())}"
        )

    engine = _ENGINES[engine_name](config)

    if not engine.is_available():
        raise OCREngineError(
            f"OCR engine '{engine_name}' is not available. "
            f"Please install the required dependencies."
        )

    return engine
