#!/usr/bin/env python3
"""Firer-Profiler – command-line entry point.

Examples
--------
List available NN models::

    python main.py --list-models

Run on a video file with ResNet50::

    python main.py --invid footage.mp4 --model resnet50

Run on a video file with a custom saved model::

    python main.py --invid footage.mp4 --model custom --model-path /path/to/model

Live stream with MobileNet, manual ROI & perspective correction::

    python main.py --stream \\
        --instream rtsp://admin:admin@192.168.1.104/feed \\
        --model mobilenet --roi --persp
"""

import argparse
import logging
import sys

from firer_profiler.inference.models import SUPPORTED_MODELS
from firer_profiler.pipeline import FirerProfilerPipeline, PipelineConfig


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="firer-profiler",
        description=(
            "Firer-Profiler: automated bullet-hit counter using "
            "computer vision and neural-network inference."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # -------------------------------------------------------------------
    # Input source
    # -------------------------------------------------------------------
    src = parser.add_mutually_exclusive_group()
    src.add_argument(
        "--invid",
        metavar="PATH",
        help="Path to a local video file.",
    )
    src.add_argument(
        "--stream",
        metavar="URL",
        help=(
            "RTSP / HTTP stream URL (e.g. "
            "rtsp://admin:pass@192.168.1.104/feed)."
        ),
    )

    # -------------------------------------------------------------------
    # CV operations
    # -------------------------------------------------------------------
    parser.add_argument(
        "--roi",
        action="store_true",
        default=False,
        help="Interactively select the Region-of-Interest (default: use pre-calibrated ROI).",
    )
    parser.add_argument(
        "--persp",
        action="store_true",
        default=False,
        help="Interactively correct perspective (default: use pre-calibrated matrix).",
    )
    parser.add_argument(
        "--bg",
        action="store_true",
        default=False,
        help="Remove background from each frame before display.",
    )

    # -------------------------------------------------------------------
    # Neural-network model selection
    # -------------------------------------------------------------------
    parser.add_argument(
        "--model",
        choices=SUPPORTED_MODELS,
        default="resnet50",
        metavar="MODEL",
        help=(
            "Neural-network model for bullet-hole classification. "
            f"Choices: {', '.join(SUPPORTED_MODELS)}  (default: resnet50)."
        ),
    )
    parser.add_argument(
        "--model-path",
        metavar="PATH",
        default=None,
        help=(
            "Path to a saved Keras model (SavedModel directory or .keras file). "
            "Required when --model=custom; overrides built-in weights for other choices."
        ),
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.80,
        metavar="FLOAT",
        help="Confidence threshold for accepting a detection as a hit (default: 0.80).",
    )

    # -------------------------------------------------------------------
    # Utility
    # -------------------------------------------------------------------
    parser.add_argument(
        "--list-models",
        action="store_true",
        default=False,
        help="Print available NN model choices and exit.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        default=False,
        help="Suppress all OpenCV display windows (useful for headless runs).",
    )
    parser.add_argument(
        "--out",
        metavar="PATH",
        default=None,
        help="Save the captured frame-stream as a .npy file at this path.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=5,
        metavar="N",
        help="Target capture frame-rate (default: 5).",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        default=False,
        help="Enable verbose logging.",
    )

    return parser


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    )

    # ------------------------------------------------------------------
    # --list-models: just print choices and exit
    # ------------------------------------------------------------------
    if args.list_models:
        print("Available NN models for inference:")
        for name in SUPPORTED_MODELS:
            suffix = "  ← default" if name == "resnet50" else ""
            print(f"  {name}{suffix}")
        return 0

    # ------------------------------------------------------------------
    # Validate input source
    # ------------------------------------------------------------------
    if args.invid is None and args.stream is None:
        parser.error(
            "Specify a video source with --invid <path> or --stream <url>."
        )

    source = args.invid if args.invid is not None else args.stream

    # ------------------------------------------------------------------
    # Validate model + model-path combination
    # ------------------------------------------------------------------
    if args.model == "custom" and args.model_path is None:
        parser.error("--model=custom requires --model-path to be specified.")

    # ------------------------------------------------------------------
    # Build and run pipeline
    # ------------------------------------------------------------------
    cfg = PipelineConfig(
        source=source,
        manual_roi=args.roi,
        manual_perspective=args.persp,
        remove_bg=args.bg,
        model_type=args.model,
        model_path=args.model_path,
        threshold=args.threshold,
        show_display=not args.no_display,
        save_stream=args.out is not None,
        out_path=args.out,
        target_fps=args.fps,
    )

    pipeline = FirerProfilerPipeline(cfg)
    pipeline.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
