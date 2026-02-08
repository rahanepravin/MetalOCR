"""Tests for data models."""

from metalocr.models import BoundingBox, CircleParams, OCRResult, TextSegment, TimingInfo


class TestBoundingBox:
    def test_creation(self):
        bb = BoundingBox(x=10, y=20, width=100, height=50)
        assert bb.x == 10
        assert bb.y == 20
        assert bb.width == 100
        assert bb.height == 50

    def test_frozen(self):
        bb = BoundingBox(x=10, y=20, width=100, height=50)
        try:
            bb.x = 99
            assert False, "Should have raised"
        except AttributeError:
            pass


class TestCircleParams:
    def test_creation(self):
        cp = CircleParams(center_x=100.0, center_y=200.0, inner_radius=50.0, outer_radius=150.0)
        assert cp.center_x == 100.0
        assert cp.inner_radius == 50.0
        assert cp.outer_radius == 150.0


class TestTextSegment:
    def test_creation_minimal(self):
        seg = TextSegment(text="ABC", confidence=0.95)
        assert seg.text == "ABC"
        assert seg.confidence == 0.95
        assert seg.bbox is None

    def test_creation_with_bbox(self):
        bb = BoundingBox(x=0, y=0, width=50, height=20)
        seg = TextSegment(text="XYZ", confidence=0.8, bbox=bb)
        assert seg.bbox.width == 50


class TestOCRResult:
    def test_defaults(self):
        result = OCRResult(text="hello", confidence=0.9)
        assert result.text == "hello"
        assert result.segments == []
        assert result.pattern_matched is False
        assert result.circle is None
        assert result.timing is None

    def test_full(self):
        timing = TimingInfo(total=1.5, image_load=0.1, ocr=0.8)
        result = OCRResult(
            text="9 C 25",
            confidence=0.85,
            segments=[TextSegment(text="9", confidence=0.9)],
            pattern_matched=True,
            timing=timing,
        )
        assert result.timing.total == 1.5
        assert len(result.segments) == 1
