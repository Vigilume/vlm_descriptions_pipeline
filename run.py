"""Simple CLI for running the CCTV video description pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from pipeline import (
    DEFAULT_BERT_THRESHOLD,
    DEFAULT_MODEL_ID,
    SurveillanceDescriptionPipeline,
)
from sampler import DEFAULT_SAMPLE_FPS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate CCTV video descriptions and merged surveillance events using Qwen2.5-VL."
    )
    parser.add_argument(
        "--video",
        required=True,
        help="Path to the input video file.",
    )
    parser.add_argument(
        "--out",
        default="output.json",
        help="Path to save the final JSON report (default: output.json).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_ID,
        help=f"Hugging Face model ID (default: {DEFAULT_MODEL_ID}).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=DEFAULT_SAMPLE_FPS,
        help=f"Uniform sampling rate in FPS per chunk (default: {DEFAULT_SAMPLE_FPS}).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_BERT_THRESHOLD,
        help=f"BERTScore F1 threshold for merging consecutive chunks (default: {DEFAULT_BERT_THRESHOLD}).",
    )
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help="Disable model thinking/reasoning mode (enabled by default for Qwen4).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    video_path = Path(args.video)
    if not video_path.is_file():
        raise FileNotFoundError(f"Input video does not exist: {video_path}")

    pipeline = SurveillanceDescriptionPipeline(
        model_id=args.model,
        bert_score_threshold=args.threshold,
        enable_thinking=not args.no_thinking,
    )
    report = pipeline.run(
        video_path=video_path,
        output_path=args.out,
        sample_fps=args.fps,
    )

    print("\n=== Summary ===")
    print(f"Video duration : {report.video_metadata['duration_sec']:.2f}s")
    print(f"Raw chunks     : {len(report.raw_chunks)}")
    print(f"Merged events  : {len(report.merged_events)}")
    print(f"Total latency  : {report.latency_sec['pipeline_run_total']:.2f}s (model load: {report.latency_sec['model_load']:.2f}s)")
    print(f"Peak GPU VRAM  : {report.peak_gpu_vram_gb:.2f} GB")
    for idx, event in enumerate(report.merged_events, start=1):
        print(
            f"  [{idx}] {event.start_sec:.2f}s - {event.end_sec:.2f}s "
            f"({event.event_type}, {event.merged_chunk_count} chunk(s)): {event.description}"
        )


if __name__ == "__main__":
    main()
