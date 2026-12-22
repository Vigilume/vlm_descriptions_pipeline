"""High-level orchestrator for the CCTV description pipeline (VLM-worker schema compatible)."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Optional

from merger import DEFAULT_BERT_THRESHOLD, merge_consecutive_chunks
from prompts import PROMPT_VERSION
from sampler import DEFAULT_MAX_FRAMES, DEFAULT_MAX_SIDE, DEFAULT_SAMPLE_FPS, sample_job_media
from schemas import (
    ChunkResult,
    ChunkSummary,
    DomainError,
    EventType,
    InputContractError,
    OutputStatus,
    PoisonMessageError,
    ProcessingMetadata,
    ResponseType,
    SegmentSummary,
    VLMInput,
    VLMOutput,
    build_model_version,
    format_timestamped_description,
    salvage_echo_fields,
    utc_now_iso,
    validate_output,
    validate_vlm_input,
)
from vlm import DEFAULT_MODEL_ID, QwenVLM

_UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def safe_filename(event_id: str) -> str:
    """Convert an event_id into a filesystem-safe stem (matches VLM-worker LocalFileResultSender)."""
    name = _UNSAFE_FILENAME_RE.sub("_", event_id).strip("._") or "event"
    return name[:200]


class SurveillanceDescriptionPipeline:
    """Runs VLMInput validation -> sampling -> Pass 1 captioning -> BERTScore merging -> Pass 2 summarization -> VLMOutput."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        bert_score_threshold: float = DEFAULT_BERT_THRESHOLD,
        *,
        max_chunks_per_group: Optional[int] = None,
        rescale_with_baseline: bool = False,
        vlm: Optional[Any] = None,
        merger_fn: Optional[Callable[..., list[list[ChunkResult]]]] = None,
    ) -> None:
        self.bert_score_threshold = bert_score_threshold
        self.max_chunks_per_group = max_chunks_per_group
        self.rescale_with_baseline = rescale_with_baseline
        self.vlm = vlm if vlm is not None else QwenVLM(model_id=model_id)
        self._merger_fn = merger_fn or merge_consecutive_chunks
        self.vision_provider = getattr(self.vlm, "provider_name", "VLLM")
        self.summary_provider = self.vision_provider
        self.model_version = build_model_version(
            self.vlm.model_id, self.vlm.model_id, PROMPT_VERSION
        )

    def _build_metadata(
        self,
        *,
        t_start: float,
        clip_duration_s: Optional[float] = None,
        total_chunks: int = 0,
        merged_groups: int = 0,
        total_prompt_tokens: int = 0,
        total_completion_tokens: int = 0,
        total_estimated_cost_usd: float = 0.0,
    ) -> ProcessingMetadata:
        return ProcessingMetadata(
            vision_provider=self.vision_provider,
            vision_model=self.vlm.model_id,
            summary_provider=self.summary_provider,
            summary_model=self.vlm.model_id,
            prompt_version=PROMPT_VERSION,
            clip_duration_s=clip_duration_s,
            total_chunks=total_chunks,
            merged_groups=merged_groups,
            merge_threshold=self.bert_score_threshold,
            total_prompt_tokens=total_prompt_tokens,
            total_completion_tokens=total_completion_tokens,
            total_latency_ms=round((time.perf_counter() - t_start) * 1000.0, 1),
            total_estimated_cost_usd=round(total_estimated_cost_usd, 10),
            processed_at_utc=utc_now_iso(),
        )

    def _build_error_output(
        self,
        *,
        event_id: str,
        event_type: EventType,
        zone_id: Optional[str],
        reason: str,
        meta: ProcessingMetadata,
        response_type: ResponseType = ResponseType.DOMAIN_ERROR,
    ) -> VLMOutput:
        output = VLMOutput(
            event_id=event_id,
            event_type=event_type,
            zone_id=zone_id,
            is_fight=False,
            is_fall=False,
            status=OutputStatus.ERROR,
            response_type=response_type,
            description=None,
            segments=[],
            chunks=[],
            model_version=self.model_version,
            error=(reason or "Unknown error").strip() or "Unknown error",
            metadata=meta,
        )
        return validate_output(output, event_id, event_type)

    def run_job(
        self,
        raw_job: VLMInput | dict[str, Any] | str | bytes,
        *,
        media_root: Optional[str | Path] = None,
        sample_fps: float = DEFAULT_SAMPLE_FPS,
        max_side: int = DEFAULT_MAX_SIDE,
        default_max_frames: int = DEFAULT_MAX_FRAMES,
        output_path: Optional[str | Path] = None,
    ) -> VLMOutput:
        """Process a single event detector payload and return a VLM-worker compliant VLMOutput."""
        t_start = time.perf_counter()

        # 1. Validate input contract (Layer 2 semantics)
        try:
            job = validate_vlm_input(raw_job)
        except PoisonMessageError:
            raise
        except InputContractError as exc:
            event_type, zone_id = salvage_echo_fields(exc.raw_data)
            meta = self._build_metadata(t_start=t_start)
            result = self._build_error_output(
                event_id=exc.event_id,
                event_type=event_type,
                zone_id=zone_id,
                reason=exc.reason,
                meta=meta,
            )
            self._write_if_requested(result, output_path)
            return result

        clip_duration_s: Optional[float] = None
        total_chunks = 0
        merged_groups = 0
        total_prompt_tokens = 0
        total_completion_tokens = 0

        try:
            # 2. Load & sample clip or image set (Layers 3-4)
            media_chunks, clip_duration_s = sample_job_media(
                job,
                media_root=media_root,
                sample_fps=sample_fps,
                max_side=max_side,
                multiple=self.vlm.spatial_multiple,
                default_max_frames=default_max_frames,
            )
            total_chunks = len(media_chunks)

            # 3. Pass 1: Caption every chunk in one vLLM batch (Layers 5-8)
            chunk_results = self.vlm.caption_chunks(
                media_chunks, job=job, sample_fps=sample_fps
            )
            total_prompt_tokens += sum(c.prompt_tokens for c in chunk_results)
            total_completion_tokens += sum(c.completion_tokens for c in chunk_results)

            # 4. Semantic merging of consecutive chunks (Layer 9)
            groups = self._merger_fn(
                chunk_results,
                threshold=self.bert_score_threshold,
                max_chunks_per_group=self.max_chunks_per_group,
                rescale_with_baseline=self.rescale_with_baseline,
            )
            merged_groups = len(groups)

            # 5. Pass 2: Summarize multi-chunk groups; pass through single-chunk groups (Layer 10)
            multi_indices = [i for i, g in enumerate(groups) if len(g) > 1]
            multi_summaries = self.vlm.summarize_groups(
                [groups[i] for i in multi_indices], zone_id=job.zone_id
            )
            summary_by_idx: dict[int, str] = {}
            for idx, (text, p_toks, c_toks) in zip(multi_indices, multi_summaries):
                summary_by_idx[idx] = text
                total_prompt_tokens += p_toks
                total_completion_tokens += c_toks

            # 6. Assemble segments[], chunks[], timestamped description, metadata (Layer 11)
            segments: list[SegmentSummary] = []
            chunk_rows: list[ChunkSummary] = []
            for group_idx, group in enumerate(groups):
                was_summarized = group_idx in summary_by_idx
                summary_text = (
                    summary_by_idx[group_idx] if was_summarized else group[0].description
                )
                segments.append(
                    SegmentSummary(
                        group_index=group_idx,
                        event_type=group[0].event_type,
                        start_s=group[0].start_s,
                        end_s=group[-1].end_s,
                        chunk_count=len(group),
                        summary_text=summary_text,
                        was_summarized_by_llm=was_summarized,
                    )
                )
                for chunk in group:
                    chunk_rows.append(
                        ChunkSummary(
                            chunk_index=chunk.chunk_index,
                            group_index=group_idx,
                            event_type=chunk.event_type,
                            start_s=chunk.start_s,
                            end_s=chunk.end_s,
                            description=chunk.description,
                        )
                    )
            chunk_rows.sort(key=lambda c: c.chunk_index)

            meta = self._build_metadata(
                t_start=t_start,
                clip_duration_s=clip_duration_s,
                total_chunks=total_chunks,
                merged_groups=merged_groups,
                total_prompt_tokens=total_prompt_tokens,
                total_completion_tokens=total_completion_tokens,
            )
            output = VLMOutput(
                event_id=job.event_id,
                event_type=job.event_type,
                zone_id=job.zone_id,
                is_fight=job.is_fight,
                is_fall=job.is_fall,
                status=OutputStatus.OK,
                response_type=ResponseType.OK,
                description=format_timestamped_description(segments),
                segments=segments,
                chunks=chunk_rows,
                model_version=self.model_version,
                error=None,
                metadata=meta,
            )
            result = validate_output(output, job.event_id, job.event_type)

        except DomainError as exc:
            meta = self._build_metadata(
                t_start=t_start,
                clip_duration_s=clip_duration_s,
                total_chunks=total_chunks,
                merged_groups=merged_groups,
                total_prompt_tokens=total_prompt_tokens,
                total_completion_tokens=total_completion_tokens,
            )
            result = self._build_error_output(
                event_id=job.event_id,
                event_type=job.event_type,
                zone_id=job.zone_id,
                reason=exc.reason,
                meta=meta,
            )
        except Exception as exc:
            meta = self._build_metadata(
                t_start=t_start,
                clip_duration_s=clip_duration_s,
                total_chunks=total_chunks,
                merged_groups=merged_groups,
                total_prompt_tokens=total_prompt_tokens,
                total_completion_tokens=total_completion_tokens,
            )
            result = self._build_error_output(
                event_id=job.event_id,
                event_type=job.event_type,
                zone_id=job.zone_id,
                reason=f"Internal pipeline error: {type(exc).__name__}: {exc}",
                meta=meta,
            )

        self._write_if_requested(result, output_path)
        return result

    def run_jobs(
        self,
        raw_jobs: list[Any],
        *,
        media_root: Optional[str | Path] = None,
        sample_fps: float = DEFAULT_SAMPLE_FPS,
        max_side: int = DEFAULT_MAX_SIDE,
        default_max_frames: int = DEFAULT_MAX_FRAMES,
        out_dir: Optional[str | Path] = None,
    ) -> tuple[list[VLMOutput], list[dict[str, Any]]]:
        """Process a batch of event detector payloads without reloading the VLM.

        Poison messages (malformed JSON / missing event_id) are collected in the
        returned ``dlq`` list rather than aborting the batch.
        """
        results: list[VLMOutput] = []
        dlq: list[dict[str, Any]] = []
        target_dir = Path(out_dir) if out_dir is not None else None

        for idx, raw_job in enumerate(raw_jobs):
            try:
                result = self.run_job(
                    raw_job,
                    media_root=media_root,
                    sample_fps=sample_fps,
                    max_side=max_side,
                    default_max_frames=default_max_frames,
                )
            except PoisonMessageError as exc:
                dlq.append({"index": idx, "reason": exc.reason, "body": raw_job})
                continue

            results.append(result)
            if target_dir is not None:
                self._write_if_requested(
                    result, target_dir / f"{safe_filename(result.event_id)}.json"
                )

        return results, dlq

    @staticmethod
    def _write_if_requested(
        result: VLMOutput, output_path: Optional[str | Path]
    ) -> None:
        if output_path is None:
            return
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
