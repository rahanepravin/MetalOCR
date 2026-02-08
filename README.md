# MetalOCR

Offline OCR for reading embossed/engraved part numbers from round metal industrial components. Text is arranged **circularly** around a central hub (like text on a coin), requiring polar unwrapping before OCR.

![Sample unwrapped strip](docs/unwrapped_sample.png)

## Features

- **Circular text detection** — Automatically finds the metal part, detects the text ring boundaries via Hough circles and radial intensity profiling
- **Polar unwrapping** — Converts the annular text region into a flat rectangular strip using `cv2.remap()` with 30-degree overlap to handle the seam
- **Two-phase preprocessing** — Phase A (before circle detection): grayscale, blur, CLAHE. Phase B (before OCR): aggressive CLAHE, bilateral filter, unsharp mask, morphology, inversion check
- **PaddleOCR 3.x integration** — Uses PP-OCRv5 for text detection and recognition
- **Post-processing** — Text assembly with overlap deduplication, character correction, and pattern-based validation
- **Debug image export** — Save all intermediate processing stages for inspection

## Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/metalocr.git
cd metalocr

# Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/macOS

# Install dependencies
pip install -r requirements.txt

# Install the package in editable mode
pip install -e .
```

> **Note:** PaddlePaddle 3.3.0 has a known oneDNN bug on Windows. The requirements pin `paddlepaddle==3.0.0` which works correctly.

## Quick Start

### CLI

```bash
# Basic usage — outputs the extracted text
metalocr image.bmp

# Quiet mode — just the text string
metalocr image.bmp -q

# Verbose — timing breakdown, segments, confidence
metalocr image.bmp -v

# JSON output
metalocr image.bmp -o json

# GPU inference
metalocr image.bmp -d gpu

# Save intermediate debug images
metalocr image.bmp --save-debug ./debug/

# Custom config
metalocr image.bmp --config custom.yaml
```

### Python API

```python
# Simple one-shot
from metalocr import read_part_number

result = read_part_number("image.bmp")
print(result.text)        # "9 C 25 K10A H1382 JL3W-4851-BB"
print(result.confidence)  # 0.85

# Reusable instance (model loaded once)
from metalocr import MetalOCR

ocr = MetalOCR(device="cpu")
for path in image_files:
    result = ocr.read(path)
    print(f"{path}: {result.text} ({result.confidence:.0%})")
```

## How It Works

### Pipeline

```
Image → Grayscale → Blur → CLAHE → Circle Detection → Polar Unwrap
     → CLAHE → Bilateral → Sharpen → Morphology → Inversion Check
     → PaddleOCR → Text Assembly → Char Correction → Pattern Match → Result
```

### Circle Detection

1. **Hough circles** detect the outer edge of the circular part
2. **Radial intensity profiling** (360 rays from center outward) finds the text ring inner/outer boundaries by analyzing intensity gradients and variance

### Polar Unwrap

Custom `cv2.remap()` with numpy meshgrid maps `(angle, radius) → (x, y)` to produce a rectangular strip (~2500x120 px). A 30-degree angular overlap past 360 degrees handles text at the seam boundary.

## Project Structure

```
src/metalocr/
├── __init__.py              # Public API: read_part_number(), MetalOCR
├── __main__.py              # python -m metalocr support
├── cli.py                   # CLI (argparse)
├── config.py                # Config loading from YAML
├── exceptions.py            # Custom exception hierarchy
├── models.py                # Dataclasses: OCRResult, CircleParams, TextSegment
├── io/
│   ├── image_loader.py      # BMP/PNG/JPG loading via Pillow → BGR numpy
│   └── result_formatter.py  # Text/JSON output formatting
├── preprocessing/
│   ├── base.py              # PreprocessingStep ABC
│   ├── pipeline.py          # Chains steps in sequence
│   ├── grayscale.py         # BGR → grayscale
│   ├── contrast.py          # CLAHE adaptive contrast
│   ├── denoise.py           # Gaussian blur, bilateral filter
│   ├── sharpen.py           # Unsharp masking
│   ├── threshold.py         # Adaptive thresholding
│   ├── morphology.py        # Morphological close/open/dilate/erode
│   └── normalize.py         # Intensity normalization, inversion check
├── geometry/
│   ├── circle_detector.py   # Hough circles + radial profiling
│   ├── polar_unwrap.py      # Annular polar-to-cartesian unwrap
│   └── roi_extractor.py     # Region of interest helpers
├── ocr/
│   ├── base.py              # OCREngine ABC
│   ├── paddle_engine.py     # PaddleOCR 3.x wrapper
│   └── engine_factory.py    # Factory for engine creation
├── postprocessing/
│   ├── text_assembler.py    # Merge segments, handle wrap-around
│   ├── char_corrector.py    # Fix common OCR misreads (0/O, 1/I)
│   └── pattern_matcher.py   # Validate against part number format
└── pipeline/
    └── orchestrator.py      # End-to-end pipeline coordination
```

## Configuration

Default settings are in `config.yaml`. Key parameters:

| Section | Parameter | Default | Description |
|---------|-----------|---------|-------------|
| `preprocessing.phase_a` | `clahe_clip_limit` | 2.0 | CLAHE contrast for circle detection |
| `preprocessing.phase_b` | `clahe_clip_limit` | 4.0 | Aggressive CLAHE for OCR |
| `geometry.polar_unwrap` | `output_width` | 2500 | Unwrapped strip width (px) |
| `geometry.polar_unwrap` | `overlap_degrees` | 30 | Angular overlap for seam handling |
| `ocr` | `confidence_threshold` | 0.3 | Minimum segment confidence |

## Testing

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

## Environment Variables

| Variable | Description |
|----------|-------------|
| `PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True` | Skip PaddleX connectivity check (faster startup) |
| `METALOCR_USE_GPU=1` | Force GPU usage |

## Requirements

- Python 3.10+
- OpenCV (headless)
- NumPy
- Pillow
- PaddlePaddle 3.0.0
- PaddleOCR 3.x
- PyYAML

## License

MIT
