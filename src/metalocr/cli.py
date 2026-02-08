"""Command-line interface for MetalOCR."""

from __future__ import annotations

import argparse
import logging
import sys

from metalocr.config import load_config
from metalocr.exceptions import MetalOCRError
from metalocr.io.result_formatter import format_result
from metalocr.pipeline.orchestrator import OCRPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="metalocr",
        description="Read embossed/engraved part numbers from metal component images.",
    )
    parser.add_argument(
        "image",
        help="Path to the input image (BMP, PNG, JPG).",
    )
    parser.add_argument(
        "-o", "--output",
        choices=["text", "json"],
        default=None,
        help="Output format (default: text).",
    )
    parser.add_argument(
        "-d", "--device",
        choices=["cpu", "gpu"],
        default="cpu",
        help="Device for OCR inference (default: cpu).",
    )
    parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Output only the extracted text string.",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Show detailed output with timing and segments.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to a YAML configuration file.",
    )
    parser.add_argument(
        "--save-debug",
        default=None,
        metavar="DIR",
        help="Save intermediate/debug images to the specified directory.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    # Configure logging
    if args.verbose:
        logging.basicConfig(
            level=logging.DEBUG,
            format="%(name)s | %(message)s",
        )
    elif not args.quiet:
        logging.basicConfig(
            level=logging.WARNING,
            format="%(message)s",
        )

    try:
        config = load_config(args.config)

        if args.device == "gpu":
            config.ocr.paddle.use_gpu = True
        if args.output:
            config.output.format = args.output
        if args.verbose:
            config.output.verbose = True

        pipeline = OCRPipeline(config=config)
        result = pipeline.process(args.image, save_debug=args.save_debug)

        if args.quiet:
            print(result.text)
        else:
            fmt = config.output.format
            verbose = config.output.verbose
            print(format_result(result, fmt=fmt, verbose=verbose))

    except MetalOCRError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
