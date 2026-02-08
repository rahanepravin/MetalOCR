"""Custom exception hierarchy for MetalOCR."""


class MetalOCRError(Exception):
    """Base exception for all MetalOCR errors."""


class ImageLoadError(MetalOCRError):
    """Failed to load or validate an image file."""


class CircleDetectionError(MetalOCRError):
    """Failed to detect the central circle in the image."""


class PolarUnwrapError(MetalOCRError):
    """Failed to perform polar-to-cartesian unwrapping."""


class OCREngineError(MetalOCRError):
    """OCR engine initialization or inference failure."""


class ConfigError(MetalOCRError):
    """Configuration loading or validation error."""


class PostProcessingError(MetalOCRError):
    """Post-processing step failure."""
