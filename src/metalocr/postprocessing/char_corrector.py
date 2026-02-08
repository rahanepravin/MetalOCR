"""Context-aware character correction for common OCR misreads.

In metal part numbers, certain characters are frequently confused:
- 0 (zero) vs O (letter O)
- 1 (one) vs I (letter I) vs l (lowercase L)
- 5 vs S
- 8 vs B

This module uses position context and the known part number format
to apply corrections.
"""

from __future__ import annotations

import re

from metalocr.models import TextSegment


class CharCorrector:
    """Fix common OCR character misreads using context."""

    # Known format: 9 C 25 K10A H1382 JL3W-4851-BB
    # Positions:    D L DD LDDA LDDDD LLDD-DDDD-LL
    # where D=digit, L=letter, A=alphanumeric

    def correct_text(self, text: str) -> str:
        """Apply context-aware corrections to the assembled text.

        Args:
            text: Raw assembled text from OCR.

        Returns:
            Corrected text.
        """
        text = self._normalize_whitespace(text)
        text = self._fix_common_substitutions(text)
        text = self._fix_dash_segment(text)
        return text

    def correct_segment(self, segment: TextSegment) -> TextSegment:
        """Correct a single text segment."""
        corrected = self._fix_common_substitutions(segment.text)
        if corrected == segment.text:
            return segment
        return TextSegment(
            text=corrected,
            confidence=segment.confidence,
            bbox=segment.bbox,
            angle_start=segment.angle_start,
            angle_end=segment.angle_end,
        )

    def _normalize_whitespace(self, text: str) -> str:
        """Normalize spaces and remove artifacts."""
        # Replace common OCR artifacts
        text = text.replace("|", "")
        text = text.replace("\\", "")
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _fix_common_substitutions(self, text: str) -> str:
        """Fix character-level misreads based on context."""
        # In the dashed segment (e.g., JL3W-4851-BB), fix digit/letter confusion
        # General rules for alphanumeric tokens:

        # Replace lowercase with uppercase
        text = text.upper()

        # Fix 'l' (lowercase L) → should be either I or 1
        text = text.replace("L", "L")  # Already upper, but ensure

        # The letter 'O' in positions that should be digits → '0'
        # The digit '0' in positions that should be letters → 'O'
        # These are context-dependent, handled in pattern_matcher

        return text

    def _fix_dash_segment(self, text: str) -> str:
        """Fix the dashed part number segment (e.g., JL3W-4851-BB).

        Common misreads in the dash segment:
        - Missing or extra dashes
        - Spaces instead of dashes
        """
        # Look for a pattern like XXXX DDDD XX that should be XXXX-DDDD-XX
        pattern = r"([A-Z0-9]{3,5})\s+(\d{4})\s+([A-Z]{2})"
        match = re.search(pattern, text)
        if match:
            replacement = f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
            text = text[: match.start()] + replacement + text[match.end() :]

        return text
