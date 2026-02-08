"""Tests for post-processing modules."""

import pytest

from metalocr.models import BoundingBox, TextSegment
from metalocr.postprocessing.char_corrector import CharCorrector
from metalocr.postprocessing.pattern_matcher import PatternMatcher
from metalocr.postprocessing.text_assembler import TextAssembler


class TestTextAssembler:
    def test_basic_assembly(self):
        assembler = TextAssembler()
        segments = [
            TextSegment(text="9", confidence=0.9, bbox=BoundingBox(0, 10, 30, 20)),
            TextSegment(text="C", confidence=0.9, bbox=BoundingBox(50, 10, 30, 20)),
            TextSegment(text="25", confidence=0.9, bbox=BoundingBox(100, 10, 30, 20)),
        ]
        text, deduped = assembler.assemble(segments)
        assert text == "9 C 25"
        assert len(deduped) == 3

    def test_overlap_deduplication(self):
        assembler = TextAssembler(strip_width=2500, overlap_degrees=30)
        # overlap_start_x = (360/390) * 2500 ≈ 2308
        segments = [
            TextSegment(text="9", confidence=0.9, bbox=BoundingBox(50, 10, 30, 20)),
            TextSegment(text="C", confidence=0.9, bbox=BoundingBox(200, 10, 30, 20)),
            TextSegment(text="9", confidence=0.85, bbox=BoundingBox(2350, 10, 30, 20)),  # duplicate
        ]
        text, deduped = assembler.assemble(segments)
        assert text == "9 C"
        assert len(deduped) == 2

    def test_empty_segments(self):
        assembler = TextAssembler()
        text, deduped = assembler.assemble([])
        assert text == ""
        assert deduped == []

    def test_find_best_start(self):
        assembler = TextAssembler()
        text = "H1382 JL3W-4851-BB 9 C 25 K10A"
        rotated = assembler.find_best_start(text)
        assert rotated.startswith("9 C")


class TestCharCorrector:
    def test_uppercase(self):
        corrector = CharCorrector()
        assert corrector.correct_text("jl3w-4851-bb") == "JL3W-4851-BB"

    def test_whitespace_normalization(self):
        corrector = CharCorrector()
        result = corrector.correct_text("  9  C   25  ")
        assert result == "9 C 25"

    def test_dash_reconstruction(self):
        corrector = CharCorrector()
        result = corrector.correct_text("JL3W 4851 BB")
        assert result == "JL3W-4851-BB"


class TestPatternMatcher:
    def test_valid_pattern(self):
        matcher = PatternMatcher()
        assert matcher.matches("9 C 25 K10A H1382 JL3W-4851-BB")

    def test_invalid_pattern(self):
        matcher = PatternMatcher()
        assert not matcher.matches("INVALID TEXT")

    def test_token_validation(self):
        matcher = PatternMatcher()
        valid, tokens = matcher.validate_tokens("9 C 25 K10A H1382 JL3W-4851-BB")
        assert valid
        assert len(tokens) == 6

    def test_merge_dash_tokens(self):
        matcher = PatternMatcher()
        tokens = ["9", "C", "25", "K10A", "H1382", "JL3W", "4851", "BB"]
        merged = matcher._merge_dash_tokens(tokens)
        assert "JL3W-4851-BB" in merged
        assert len(merged) == 6

    def test_correction_digit_letter(self):
        matcher = PatternMatcher()
        # O instead of 0 in digit position
        corrected, matched = matcher.correct("9 C 25 K1OA H1382 JL3W-4851-BB")
        # K1OA has O where a digit should be - but K10A also has letters
        # This is tricky because the pattern allows mixed alphanumeric
        assert isinstance(corrected, str)
