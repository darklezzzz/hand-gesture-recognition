"""CLI entrypoint for `python -m deeplearning.report`."""

from __future__ import annotations

import argparse
from pathlib import Path

from deeplearning.config import OUTPUTS_DIR, PROCESSED_DATA_DIR
from deeplearning.report.benchmark import run_live_benchmark, run_smoke_pipeline
from deeplearning.report.tables import generate_week8_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUTS_DIR / "week8")
    parser.add_argument("--root", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--smoke", action="store_true", help="Run 15-class detector->crop->classifier pipeline check")
    parser.add_argument("--benchmark", action="store_true", help="Run 200-frame pipeline latency and throughput benchmark")
    parser.add_argument("--no-camera", action="store_true", help="Skip live webcam capture during --benchmark")
    parser.add_argument("--no-preview", action="store_true", help="Disable OpenCV preview window during camera capture")
    args = parser.parse_args()
    try:
        generate_week8_report(args.output, args.root, args.device)
        if args.smoke:
            run_smoke_pipeline(out_dir=args.output, root=args.root, device_name=args.device)
        if args.benchmark:
            run_live_benchmark(
                out_dir=args.output,
                root=args.root,
                with_camera=not args.no_camera,
                preview=not args.no_preview,
            )
        print(f"Week 8 report artifacts generated in {args.output}")
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
