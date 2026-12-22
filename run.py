"""CLI for running the CCTV description pipeline with VLM-worker input/output schemas."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from merger import DEFAULT_BERT_THRESHOLD
from pipeline import SurveillanceDescriptionPipeline
from sampler import DEFAULT_MAX_FRAMES, DEFAULT_MAX_SIDE, DEFAULT_SAMPLE_FPS
from schemas import OutputStatus, VLMOutput
from vlm import DEFAULT_MODEL_ID


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the CCTV VLM description pipeline on Event Detector JSON input(s) "
            "and emit VLM-worker compliant VLMOutput JSON."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        help=(
            "Path to a JSON file containing a single VLMInput event object "
            "or a JSON list of VLMInput event objects (like VLM-worker samples/sample_jobs.json)."
        ),
    )
    parser.add_argument(
        "--media-root",
        default=None,
        help=(
            "Optional root directory for resolving relative clip_path/frame_paths "
            "(mirrors VLM-worker SHARED_STORAGE_ROOT)."
        ),
    )
    parser.add_argument(
        "--out",
        default="output.json",
        help="Path to save the final VLMOutput JSON (object for single job, list for batch).",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Optional directory to also write one <event_id>.json file per processed event.",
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
        help=f"Uniform sampling rate in FPS per 3s video chunk (default: {DEFAULT_SAMPLE_FPS}).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_BERT_THRESHOLD,
        help=f"BERTScore F1 threshold for merging consecutive chunks (default: {DEFAULT_BERT_THRESHOLD}).",
    )
    parser.add_argument(
        "--max-side",
        type=int,
        default=DEFAULT_MAX_SIDE,
        help=f"Maximum resized frame side in pixels (default: {DEFAULT_MAX_SIDE}).",
    )
    parser.add_argument(
        "--default-max-frames",
        type=int,
        default=DEFAULT_MAX_FRAMES,
        help=f"Default frame cap for normal_scene frame_paths when max_frames is null (default: {DEFAULT_MAX_FRAMES}).",
    )
    parser.add_argument(
        "--rescale-with-baseline",
        action="store_true",
        help="Enable BERTScore rescale_with_baseline (matches VLM-worker default when using ~0.30 threshold).",
    )
    return parser.parse_args()


def _print_result_summary(result: VLMOutput) -> None:
    meta = result.metadata
    print(f"\n=== Event: {result.event_id} ({result.event_type.value}) ===")
    print(f"Zone           : {result.zone_id}")
    print(f"Status         : {result.status.value} ({result.response_type.value})")
    print(f"Flags          : is_fight={result.is_fight}, is_fall={result.is_fall}")
    print(f"Model version  : {result.model_version}")
    if meta.clip_duration_s is not None:
        print(f"Clip duration  : {meta.clip_duration_s:.2f}s")
    print(
        f"Chunks / Groups: {meta.total_chunks} chunk(s) -> {meta.merged_groups} segment(s)"
    )
    print(
        f"Tokens         : prompt={meta.total_prompt_tokens}, completion={meta.total_completion_tokens}"
    )
    print(f"Latency        : {meta.total_latency_ms:.1f} ms")

    if result.status is OutputStatus.OK:
        print("Description    :")
        for line in (result.description or "").splitlines():
            print(f"  {line}")
    else:
        print(f"Error          : {result.error}")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input JSON file does not exist: {input_path}")

    raw_text = input_path.read_text(encoding="utf-8")
    parsed: Any = json.loads(raw_text)

    pipeline = SurveillanceDescriptionPipeline(
        model_id=args.model,
        bert_score_threshold=args.threshold,
        rescale_with_baseline=args.rescale_with_baseline,
    )

    if isinstance(parsed, list):
        results, dlq = pipeline.run_jobs(
            parsed,
            media_root=args.media_root,
            sample_fps=args.fps,
            max_side=args.max_side,
            default_max_frames=args.default_max_frames,
            out_dir=args.out_dir,
        )
        _write_json(Path(args.out), [r.model_dump(mode="json") for r in results])
        for result in results:
            _print_result_summary(result)
        if dlq:
            print(f"\nSkipped {len(dlq)} poison message(s) (DLQ):")
            for item in dlq:
                print(f"  [index={item['index']}] {item['reason']}")
    else:
        result = pipeline.run_job(
            parsed,
            media_root=args.media_root,
            sample_fps=args.fps,
            max_side=args.max_side,
            default_max_frames=args.default_max_frames,
            output_path=args.out,
        )
        if args.out_dir is not None:
            from pipeline import safe_filename

            _write_json(
                Path(args.out_dir) / f"{safe_filename(result.event_id)}.json",
                result.model_dump(mode="json"),
            )
        _print_result_summary(result)

    print(
        f"\nModel load: {pipeline.vlm.model_load_sec:.2f}s | "
        f"Peak GPU VRAM: {pipeline.vlm.peak_gpu_vram_gb:.2f} GB"
    )
    print(f"Saved output to: {args.out}")


if __name__ == "__main__":
    main()
