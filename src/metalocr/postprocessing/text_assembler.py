"""Merge OCR text segments and handle circular wrap-around.

The unwrapped strip has ~30 degrees of overlap, so text at the seam
appears twice. This module detects and removes the duplicate region,
then assembles segments into a single string.
"""

from __future__ import annotations

from metalocr.models import TextSegment


class TextAssembler:
    """Assemble OCR segments into a single text string."""

    def __init__(self, strip_width: int = 2500, overlap_degrees: float = 30.0) -> None:
        self._strip_width = strip_width
        self._overlap_degrees = overlap_degrees

    def assemble(self, segments: list[TextSegment]) -> tuple[str, list[TextSegment]]:
        """Merge segments into a single text string.

        Handles the overlap region by detecting duplicate text at the
        end of the strip and removing it.

        Args:
            segments: Text segments sorted by x-position.

        Returns:
            Tuple of (assembled text, deduplicated segments).
        """
        if not segments:
            return "", []

        # Calculate the x-coordinate where the overlap begins
        total_angle = 360.0 + self._overlap_degrees
        overlap_start_x = (360.0 / total_angle) * self._strip_width

        # Split segments into main region and overlap region
        main_segments = []
        overlap_segments = []

        for seg in segments:
            if seg.bbox and seg.bbox.x >= overlap_start_x:
                overlap_segments.append(seg)
            else:
                main_segments.append(seg)

        # The overlap segments are duplicates of text from the beginning.
        # We keep only the main region segments, but if a segment spans
        # the boundary, we keep it if its center is in the main region.
        deduped = []
        for seg in main_segments:
            if seg.bbox:
                center_x = seg.bbox.x + seg.bbox.width / 2
                if center_x < overlap_start_x:
                    deduped.append(seg)
            else:
                deduped.append(seg)

        # If we removed everything, fall back to all main segments
        if not deduped:
            deduped = main_segments if main_segments else segments

        # Assemble text with spaces between segments
        text = " ".join(seg.text for seg in deduped)

        # Clean up extra whitespace
        text = " ".join(text.split())

        return text, deduped

    def find_best_start(self, text: str) -> str:
        """Try to find the best starting position for the circular text.

        The part number format is: 9 C 25 K10A H1382 JL3W-4851-BB
        The first token should be a single digit. We look for patterns
        that suggest the beginning of the part number.

        Args:
            text: Assembled text (may start mid-string).

        Returns:
            Text rotated to start at the likely beginning.
        """
        tokens = text.split()
        if len(tokens) <= 1:
            return text

        # Look for a single-digit token followed by a single letter
        # This pattern "9 C" or similar marks the beginning
        for i in range(len(tokens) - 1):
            tok = tokens[i]
            next_tok = tokens[i + 1]
            if (
                len(tok) <= 2
                and tok.replace("O", "0").isdigit()
                and len(next_tok) == 1
                and next_tok.isalpha()
            ):
                # Rotate so this token is first
                rotated = tokens[i:] + tokens[:i]
                return " ".join(rotated)

        return text
