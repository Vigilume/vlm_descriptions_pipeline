"""High-level orchestrator for the CCTV video description pipeline."""

import json
import time
from pathlib import Path

from merger import DEFAULT_BERT_THRESHOLD, merge_consecutive_chunks
from sampler import DEFAULT_SAMPLE_FPS, sample_video
from schemas import MergedEvent, PipelineReport
from vlm import DEFAULT_MODEL_ID, QwenVLM


class SurveillanceDescriptionPipeline:
    """Runs video sampling -> VLM captioning -> BERTScore merging -> summarization."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        bert_score_threshold: float = DEFAULT_BERT_THRESHOLD,
        enable_thinking: bool = True,
    ) -> None:
        self.bert_score_threshold = bert_score_threshold
        self.vlm = QwenVLM(model_id=model_id, enable_thinking=enable_thinking)

    def run(
        self,
        video_path: str | Path,
        output_path: str | Path,
        sample_fps: float = DEFAULT_SAMPLE_FPS,
    ) -> PipelineReport:
        t_start = time.perf_counter()

        # 1. Sample video into resized frame chunks aligned to the model's vision grid
        chunks, metadata = sample_video(
            video_path, sample_fps=sample_fps, multiple=self.vlm.spatial_multiple
        )

        # 2. Caption every chunk in one vLLM batch
        raw_chunks = self.vlm.caption_chunks(chunks, sample_fps=sample_fps)

        # 3. Merge consecutive chunks with matching event_type and BERTScore F1 >= threshold
        groups = merge_consecutive_chunks(raw_chunks, threshold=self.bert_score_threshold)

        # 4. Summarize merged groups that contain 2+ chunks
        multi_indices = [i for i, g in enumerate(groups) if len(g) > 1]
        multi_summaries = self.vlm.summarize_groups([groups[i] for i in multi_indices])
        summary_by_idx = dict(zip(multi_indices, multi_summaries))

        merged_events: list[MergedEvent] = []
        for i, group in enumerate(groups):
            merged_events.append(
                MergedEvent(
                    start_sec=group[0].start_sec,
                    end_sec=group[-1].end_sec,
                    event_type=group[0].event_type,
                    description=summary_by_idx.get(i, group[0].description),
                    reasoning=" ".join(dict.fromkeys(c.reasoning for c in group)),
                    merged_chunk_count=len(group),
                )
            )

        # 5. Build and save final JSON report
        report = PipelineReport(
            video_metadata=metadata,
            model_id=self.vlm.model_id,
            bert_score_threshold=self.bert_score_threshold,
            raw_chunks=raw_chunks,
            merged_events=merged_events,
            latency_sec={
                "model_load": round(self.vlm.model_load_sec, 3),
                "pipeline_run_total": round(time.perf_counter() - t_start, 3),
            },
            peak_gpu_vram_gb=self.vlm.peak_gpu_vram_gb,
        )

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report.model_dump(mode="json"), indent=2), encoding="utf-8")
        return report
