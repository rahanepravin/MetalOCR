"""PaddleOCR 3.x engine wrapper."""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np

from metalocr.config import OCRConfig
from metalocr.exceptions import OCREngineError
from metalocr.models import BoundingBox, TextSegment
from metalocr.ocr.base import OCREngine

logger = logging.getLogger(__name__)


class PaddleOCREngine(OCREngine):
    """OCR engine backed by PaddleOCR 3.x.

    PaddleOCR 3.x uses a new API with `predict()` instead of `ocr()`,
    and returns structured result objects.
    """

    def __init__(self, config: OCRConfig | None = None) -> None:
        self._config = config or OCRConfig()
        self._engine: Any = None

    def _ensure_loaded(self) -> None:
        """Lazy-load the PaddleOCR engine on first use."""
        if self._engine is not None:
            return

        try:
            from paddleocr import PaddleOCR
        except ImportError as e:
            raise OCREngineError(
                "PaddleOCR is not installed. Install with: pip install paddleocr paddlepaddle"
            ) from e

        # Suppress PaddleX model source check
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

        cfg = self._config.paddle
        try:
            kwargs: dict[str, Any] = {
                "use_doc_orientation_classify": False,
                "use_doc_unwarping": False,
                "use_textline_orientation": cfg.use_angle_cls,
                "lang": self._config.language,
                "text_det_thresh": cfg.det_db_thresh,
                "text_det_box_thresh": cfg.det_db_box_thresh,
                "text_recognition_batch_size": cfg.rec_batch_num,
            }
            if cfg.use_gpu:
                kwargs["device"] = "gpu"

            self._engine = PaddleOCR(**kwargs)
        except Exception as e:
            raise OCREngineError(f"Failed to initialize PaddleOCR: {e}") from e

    def recognize(self, image: np.ndarray) -> list[TextSegment]:
        """Run PaddleOCR on the image.

        Args:
            image: Preprocessed image (grayscale or BGR).

        Returns:
            List of TextSegment results sorted by x-position.
        """
        self._ensure_loaded()

        # PaddleOCR requires 3-channel (BGR) input
        if len(image.shape) == 2:
            import cv2
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        try:
            results = list(self._engine.predict(image))
        except Exception as e:
            raise OCREngineError(f"PaddleOCR inference failed: {e}") from e

        segments = []
        if not results:
            return segments

        # PaddleOCR 3.x returns result objects with a `json` property
        result = results[0]
        res_data = self._extract_result_data(result)
        if res_data is None:
            return segments

        rec_texts = res_data.get("rec_texts", [])
        rec_scores = res_data.get("rec_scores", [])
        rec_boxes = res_data.get("rec_boxes", [])

        for i, text in enumerate(rec_texts):
            confidence = float(rec_scores[i]) if i < len(rec_scores) else 0.0

            if confidence < self._config.confidence_threshold:
                continue

            bbox = None
            if i < len(rec_boxes):
                box = rec_boxes[i]
                # rec_boxes format: [x_min, y_min, x_max, y_max]
                x_min, y_min, x_max, y_max = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                bbox = BoundingBox(
                    x=x_min,
                    y=y_min,
                    width=x_max - x_min,
                    height=y_max - y_min,
                )

            segments.append(TextSegment(
                text=text,
                confidence=confidence,
                bbox=bbox,
            ))

        # Sort by x-position (left to right in unwrapped strip)
        segments.sort(key=lambda s: s.bbox.x if s.bbox else 0)

        return segments

    def _extract_result_data(self, result: Any) -> dict | None:
        """Extract the result dictionary from a PaddleOCR result object."""
        # PaddleOCR 3.x result has a `json` property that returns a dict
        if hasattr(result, "json"):
            json_data = result.json
            if isinstance(json_data, dict):
                return json_data.get("res", json_data)

        # Fallback: try `str` property
        if hasattr(result, "str"):
            str_data = result.str
            if isinstance(str_data, dict):
                return str_data.get("res", str_data)

        return None

    def is_available(self) -> bool:
        """Check if PaddleOCR is importable."""
        try:
            import paddleocr  # noqa: F401
            return True
        except ImportError:
            return False
