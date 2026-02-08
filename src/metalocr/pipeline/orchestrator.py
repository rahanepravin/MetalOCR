"""End-to-end pipeline orchestration for circular text OCR.

Coordinates all stages:
1. Image loading
2. Phase A preprocessing (for circle detection)
3. Circle detection
4. Polar unwrapping
5. Phase B preprocessing (for OCR)
6. OCR recognition
7. Post-processing (assembly, correction, validation)
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from metalocr.config import MetalOCRConfig, load_config
from metalocr.exceptions import MetalOCRError
from metalocr.geometry.circle_detector import CircleDetector
from metalocr.geometry.polar_unwrap import PolarUnwrapper
from metalocr.io.image_loader import load_image
from metalocr.models import OCRResult, TextSegment, TimingInfo
from metalocr.ocr.base import OCREngine
from metalocr.ocr.engine_factory import create_engine
from metalocr.postprocessing.char_corrector import CharCorrector
from metalocr.postprocessing.pattern_matcher import PatternMatcher
from metalocr.postprocessing.text_assembler import TextAssembler
from metalocr.preprocessing.contrast import CLAHEStep
from metalocr.preprocessing.denoise import BilateralFilterStep, GaussianBlurStep
from metalocr.preprocessing.grayscale import GrayscaleStep
from metalocr.preprocessing.morphology import MorphologyStep
from metalocr.preprocessing.normalize import InversionCheckStep
from metalocr.preprocessing.pipeline import PreprocessingPipeline
from metalocr.preprocessing.sharpen import UnsharpMaskStep

logger = logging.getLogger(__name__)


class OCRPipeline:
    """End-to-end pipeline for reading part numbers from metal components."""

    def __init__(
        self,
        config: MetalOCRConfig | None = None,
        engine: OCREngine | None = None,
    ) -> None:
        self._config = config or load_config()
        self._engine = engine
        self._circle_detector = CircleDetector(self._config.geometry)
        self._unwrapper = PolarUnwrapper(self._config.geometry.polar_unwrap)
        self._assembler = TextAssembler(
            strip_width=self._config.geometry.polar_unwrap.output_width,
            overlap_degrees=self._config.geometry.polar_unwrap.overlap_degrees,
        )
        self._corrector = CharCorrector()
        self._matcher = PatternMatcher(self._config.postprocessing)

        # Build Phase A pipeline (before circle detection)
        pa = self._config.preprocessing.phase_a
        self._phase_a = PreprocessingPipeline([
            GrayscaleStep(),
            GaussianBlurStep(kernel_size=pa.blur_kernel_size),
            CLAHEStep(clip_limit=pa.clahe_clip_limit, grid_size=pa.clahe_grid_size),
        ])

        # Build Phase B pipeline (after unwrap, before OCR)
        pb = self._config.preprocessing.phase_b
        self._phase_b = PreprocessingPipeline([
            CLAHEStep(clip_limit=pb.clahe_clip_limit, grid_size=pb.clahe_grid_size),
            BilateralFilterStep(
                d=pb.bilateral_d,
                sigma_color=pb.bilateral_sigma_color,
                sigma_space=pb.bilateral_sigma_space,
            ),
            UnsharpMaskStep(
                amount=pb.sharpen_amount,
                kernel_size=pb.sharpen_kernel_size,
            ),
            MorphologyStep(
                operation=pb.morph_operation,
                kernel_size=pb.morph_kernel_size,
            ),
            InversionCheckStep(),
        ])

    def _get_engine(self) -> OCREngine:
        """Lazy-load the OCR engine."""
        if self._engine is None:
            self._engine = create_engine(self._config.ocr)
        return self._engine

    def process(
        self,
        image_path: str | Path,
        save_debug: Optional[str | Path] = None,
    ) -> OCRResult:
        """Run the full OCR pipeline on an image.

        Args:
            image_path: Path to the input image.
            save_debug: Optional directory to save debug/intermediate images.

        Returns:
            OCRResult with extracted text, confidence, and metadata.
        """
        timings = {}
        debug_images: dict[str, np.ndarray] = {}
        t_start = time.perf_counter()

        # 1. Load image
        t0 = time.perf_counter()
        image = load_image(image_path)
        timings["image_load"] = time.perf_counter() - t0
        debug_images["original"] = image

        # 2. Phase A preprocessing
        t0 = time.perf_counter()
        preprocessed_a = self._phase_a.process(image, debug_images)
        timings["preprocess_a"] = time.perf_counter() - t0

        # 3. Circle detection
        t0 = time.perf_counter()
        circle = self._circle_detector.detect(preprocessed_a)
        timings["circle_detect"] = time.perf_counter() - t0
        logger.info(
            "Detected circle: center=(%.0f, %.0f) r_inner=%.0f r_outer=%.0f",
            circle.center_x, circle.center_y,
            circle.inner_radius, circle.outer_radius,
        )

        # 4. Polar unwrap (use Phase A preprocessed image)
        t0 = time.perf_counter()
        unwrapped = self._unwrapper.unwrap(preprocessed_a, circle)
        timings["polar_unwrap"] = time.perf_counter() - t0
        debug_images["unwrapped"] = unwrapped

        # 5. Phase B preprocessing
        t0 = time.perf_counter()
        ocr_ready = self._phase_b.process(unwrapped, debug_images)
        timings["preprocess_b"] = time.perf_counter() - t0
        debug_images["ocr_ready"] = ocr_ready

        # 6. OCR
        t0 = time.perf_counter()
        engine = self._get_engine()
        segments = engine.recognize(ocr_ready)
        timings["ocr"] = time.perf_counter() - t0
        logger.info("OCR found %d segments", len(segments))
        for seg in segments:
            logger.debug("  '%s' (conf=%.2f)", seg.text, seg.confidence)

        # 7. Post-processing
        t0 = time.perf_counter()
        text, deduped_segments = self._assembler.assemble(segments)
        text = self._assembler.find_best_start(text)
        text = self._corrector.correct_text(text)
        corrected_text, pattern_ok = self._matcher.correct(text)
        timings["postprocess"] = time.perf_counter() - t0

        total_time = time.perf_counter() - t_start

        # Compute overall confidence
        if deduped_segments:
            avg_conf = sum(s.confidence for s in deduped_segments) / len(deduped_segments)
        else:
            avg_conf = 0.0

        timing_info = TimingInfo(
            total=total_time,
            image_load=timings.get("image_load", 0),
            preprocess_a=timings.get("preprocess_a", 0),
            circle_detect=timings.get("circle_detect", 0),
            polar_unwrap=timings.get("polar_unwrap", 0),
            preprocess_b=timings.get("preprocess_b", 0),
            ocr=timings.get("ocr", 0),
            postprocess=timings.get("postprocess", 0),
        )

        # Save debug images if requested
        if save_debug:
            self._save_debug_images(debug_images, save_debug)

        return OCRResult(
            text=corrected_text,
            confidence=avg_conf,
            segments=deduped_segments,
            pattern_matched=pattern_ok,
            circle=circle,
            timing=timing_info,
            debug_images=debug_images,
        )

    def _save_debug_images(
        self, images: dict[str, np.ndarray], output_dir: str | Path
    ) -> None:
        """Save intermediate images for debugging."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        for name, img in images.items():
            if img is not None and isinstance(img, np.ndarray):
                path = output_dir / f"{name}.png"
                cv2.imwrite(str(path), img)
                logger.info("Saved debug image: %s", path)
