"""Output formatting for OCR results."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

from metalocr.models import OCRResult


def _clean_dict(d: dict[str, Any]) -> dict[str, Any]:
    """Remove None values and debug_images from serialization."""
    cleaned = {}
    for k, v in d.items():
        if k == "debug_images":
            continue
        if v is None:
            continue
        if isinstance(v, dict):
            cleaned[k] = _clean_dict(v)
        elif isinstance(v, list):
            cleaned[k] = [_clean_dict(i) if isinstance(i, dict) else i for i in v]
        else:
            cleaned[k] = v
    return cleaned


def format_result(result: OCRResult, fmt: str = "text", verbose: bool = False) -> str:
    """Format an OCRResult for display.

    Args:
        result: The OCR result to format.
        fmt: Output format - "text" or "json".
        verbose: Include timing and segment details in text mode.

    Returns:
        Formatted string.
    """
    if fmt == "json":
        data = _clean_dict(asdict(result))
        return json.dumps(data, indent=2)

    # Text format
    lines = [result.text]

    if verbose:
        lines.append(f"Confidence: {result.confidence:.2%}")
        lines.append(f"Pattern matched: {result.pattern_matched}")

        if result.segments:
            lines.append(f"Segments: {len(result.segments)}")
            for i, seg in enumerate(result.segments):
                lines.append(f"  [{i}] \"{seg.text}\" (conf={seg.confidence:.2f})")

        if result.circle:
            c = result.circle
            lines.append(
                f"Circle: center=({c.center_x:.0f}, {c.center_y:.0f}) "
                f"r_inner={c.inner_radius:.0f} r_outer={c.outer_radius:.0f}"
            )

        if result.timing:
            t = result.timing
            lines.append(f"Timing: {t.total:.3f}s total")
            lines.append(f"  Load:       {t.image_load:.3f}s")
            lines.append(f"  Preproc A:  {t.preprocess_a:.3f}s")
            lines.append(f"  Circle det: {t.circle_detect:.3f}s")
            lines.append(f"  Unwrap:     {t.polar_unwrap:.3f}s")
            lines.append(f"  Preproc B:  {t.preprocess_b:.3f}s")
            lines.append(f"  OCR:        {t.ocr:.3f}s")
            lines.append(f"  Postproc:   {t.postprocess:.3f}s")

    return "\n".join(lines)
