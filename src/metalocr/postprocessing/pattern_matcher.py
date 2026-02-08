"""Validate and correct OCR output against known part number patterns.

The expected format is: 9 C 25 K10A H1382 JL3W-4851-BB

Token breakdown:
  [0] 1-2 digits          (e.g., "9")
  [1] 1 uppercase letter   (e.g., "C")
  [2] 2 digits             (e.g., "25")
  [3] letter+digits+letter (e.g., "K10A")
  [4] letter+4 digits      (e.g., "H1382")
  [5] letters+digits+dash+digits+dash+letters (e.g., "JL3W-4851-BB")
"""

from __future__ import annotations

import re

from metalocr.config import PostprocessingConfig


# Individual token patterns
_TOKEN_PATTERNS = [
    (r"\d{1,2}", "1-2 digits"),
    (r"[A-Z]", "single letter"),
    (r"\d{2}", "2 digits"),
    (r"[A-Z]\d+[A-Z]", "letter+digits+letter"),
    (r"[A-Z]\d{4}", "letter+4digits"),
    (r"[A-Z0-9]+-\d{4}-[A-Z]{2}", "dash-separated code"),
]


class PatternMatcher:
    """Validate and refine OCR text against known part number patterns."""

    def __init__(self, config: PostprocessingConfig | None = None) -> None:
        self._config = config or PostprocessingConfig()
        self._full_pattern = re.compile(self._config.pattern)

    def matches(self, text: str) -> bool:
        """Check if text matches the expected part number pattern."""
        return bool(self._full_pattern.match(text.strip()))

    def validate_tokens(self, text: str) -> tuple[bool, list[str]]:
        """Validate individual tokens and attempt corrections.

        Args:
            text: The OCR text to validate.

        Returns:
            Tuple of (all_valid, list of corrected tokens).
        """
        tokens = text.strip().split()

        # Handle case where dash-separated segment was split
        tokens = self._merge_dash_tokens(tokens)

        if len(tokens) != len(_TOKEN_PATTERNS):
            return False, tokens

        corrected = []
        all_valid = True

        for i, (pattern, desc) in enumerate(_TOKEN_PATTERNS):
            if i >= len(tokens):
                all_valid = False
                break

            token = tokens[i]
            if re.fullmatch(pattern, token):
                corrected.append(token)
            else:
                fixed = self._try_fix_token(token, pattern, i)
                if fixed:
                    corrected.append(fixed)
                else:
                    corrected.append(token)
                    all_valid = False

        return all_valid, corrected

    def correct(self, text: str) -> tuple[str, bool]:
        """Attempt to correct the text to match the expected pattern.

        Args:
            text: Raw OCR text.

        Returns:
            Tuple of (corrected text, whether it matches the pattern).
        """
        # First check if it already matches
        if self.matches(text):
            return text, True

        valid, tokens = self.validate_tokens(text)
        corrected_text = " ".join(tokens)

        return corrected_text, self.matches(corrected_text)

    def _merge_dash_tokens(self, tokens: list[str]) -> list[str]:
        """Merge tokens that should be part of the dash-separated segment.

        E.g., ["JL3W", "4851", "BB"] → ["JL3W-4851-BB"]
        """
        if len(tokens) < 6:
            return tokens

        # Look for potential dash-segment parts to merge
        merged = []
        i = 0
        while i < len(tokens):
            # Check if this token + next 2 form a dash pattern
            if (
                i + 2 < len(tokens)
                and re.match(r"[A-Z0-9]{2,5}$", tokens[i])
                and re.match(r"\d{4}$", tokens[i + 1])
                and re.match(r"[A-Z]{2}$", tokens[i + 2])
                and "-" not in tokens[i]
            ):
                merged.append(f"{tokens[i]}-{tokens[i+1]}-{tokens[i+2]}")
                i += 3
            else:
                merged.append(tokens[i])
                i += 1

        return merged

    def _try_fix_token(self, token: str, pattern: str, position: int) -> str | None:
        """Attempt to fix a token by applying character substitutions."""
        # Common OCR substitutions to try
        subs = {
            "O": "0", "0": "O",
            "I": "1", "1": "I",
            "S": "5", "5": "S",
            "B": "8", "8": "B",
            "Z": "2", "2": "Z",
            "G": "6", "6": "G",
        }

        # Try single-character substitutions
        for i, char in enumerate(token):
            if char in subs:
                candidate = token[:i] + subs[char] + token[i + 1 :]
                if re.fullmatch(pattern, candidate):
                    return candidate

        # Try multiple substitutions for short tokens
        if len(token) <= 4:
            candidates = [token]
            for i, char in enumerate(token):
                if char in subs:
                    new_candidates = []
                    for c in candidates:
                        new_candidates.append(c)
                        new_candidates.append(c[:i] + subs[char] + c[i + 1 :])
                    candidates = new_candidates

            for candidate in candidates:
                if candidate != token and re.fullmatch(pattern, candidate):
                    return candidate

        return None
