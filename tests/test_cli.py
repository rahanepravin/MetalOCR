"""Tests for the CLI interface."""

import pytest

from metalocr.cli import build_parser


class TestCLIParser:
    def test_basic_args(self):
        parser = build_parser()
        args = parser.parse_args(["image.bmp"])
        assert args.image == "image.bmp"
        assert args.output is None
        assert args.device == "cpu"
        assert not args.quiet
        assert not args.verbose

    def test_all_flags(self):
        parser = build_parser()
        args = parser.parse_args([
            "image.bmp",
            "-o", "json",
            "-d", "gpu",
            "-v",
            "--save-debug", "./debug",
            "--config", "custom.yaml",
        ])
        assert args.output == "json"
        assert args.device == "gpu"
        assert args.verbose
        assert args.save_debug == "./debug"
        assert args.config == "custom.yaml"

    def test_quiet_flag(self):
        parser = build_parser()
        args = parser.parse_args(["image.bmp", "-q"])
        assert args.quiet

    def test_invalid_output_format(self):
        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["image.bmp", "-o", "xml"])
