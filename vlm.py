"""vLLM wrapper for Qwen3-VL / Qwen2.5-VL video captioning and group summarization."""
from __future__ import annotations

import os
import time
from typing import Optional

from prompts import build_chunk_prompts, build_summary_prompts
from sampler import MAX_FRAMES_PER_CHUNK, MediaChunk
from schemas import ChunkResult, VLMInput, clean_model_text, parse_chunk_response

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

DEFAULT_MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct-FP8"


def get_gpu_used_gb() -> float:
    """Measure total GPU VRAM used (works even when vLLM spawns a worker subprocess)."""
    import torch

    if not torch.cuda.is_available():
        return 0.0
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    return round((total_bytes - free_bytes) / 1024**3, 3)


def _token_counts(vllm_output) -> tuple[int, int]:
    prompt_tokens = len(getattr(vllm_output, "prompt_token_ids", None) or [])
    first = vllm_output.outputs[0] if getattr(vllm_output, "outputs", None) else None
    completion_tokens = len(getattr(first, "token_ids", None) or [])
    return prompt_tokens, completion_tokens


class QwenVLM:
    """Loads Qwen3-VL / Qwen2.5-VL with vLLM for batched captioning and summarization."""

    provider_name = "VLLM"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        gpu_memory_utilization: float = 0.80,
        max_model_len: int = 8192,
    ) -> None:
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams

        self.model_id = model_id
        t0 = time.perf_counter()

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.patch_size = getattr(self.processor.image_processor, "patch_size", 16)
        merge_size = getattr(self.processor.image_processor, "merge_size", 2)
        self.spatial_multiple = self.patch_size * merge_size  # 32 for Qwen3-VL, 28 for Qwen2.5-VL

        self.llm = LLM(
            model=model_id,
            dtype="auto",
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            limit_mm_per_prompt={"video": 1, "image": MAX_FRAMES_PER_CHUNK},
            enforce_eager=True,
        )
        self.sampling_params = SamplingParams(temperature=0.0, max_tokens=384)

        self.model_load_sec = time.perf_counter() - t0
        self.peak_gpu_vram_gb = get_gpu_used_gb()

    def _update_peak_vram(self) -> None:
        self.peak_gpu_vram_gb = max(self.peak_gpu_vram_gb, get_gpu_used_gb())

    def caption_chunks(
        self,
        chunks: list[MediaChunk],
        job: VLMInput,
        sample_fps: float,
    ) -> list[ChunkResult]:
        """Caption all media chunks in one vLLM batch and parse into ChunkResult list."""
        from qwen_vl_utils import process_vision_info

        system_prompt, user_prompt = build_chunk_prompts(job.event_type, job.zone_id)

        requests = []
        for chunk in chunks:
            if chunk.is_image_set:
                user_content = [{"type": "image", "image": img} for img in chunk.frames]
                user_content.append({"type": "text", "text": user_prompt})
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ]
                prompt = self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                image_inputs, _, _ = process_vision_info(
                    messages,
                    image_patch_size=self.patch_size,
                    return_video_kwargs=True,
                    return_video_metadata=True,
                )
                requests.append({
                    "prompt": prompt,
                    "multi_modal_data": {"image": image_inputs},
                })
            else:
                frames = (
                    chunk.frames
                    if len(chunk.frames) >= 2
                    else [chunk.frames[0], chunk.frames[0]]
                )
                w, h = frames[0].size
                messages = [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "video",
                                "video": frames,
                                "fps": sample_fps,
                                "resized_width": w,
                                "resized_height": h,
                            },
                            {"type": "text", "text": user_prompt},
                        ],
                    },
                ]
                prompt = self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                _, video_inputs, video_kwargs = process_vision_info(
                    messages,
                    image_patch_size=self.patch_size,
                    return_video_kwargs=True,
                    return_video_metadata=True,
                )
                requests.append({
                    "prompt": prompt,
                    "multi_modal_data": {"video": video_inputs},
                    "mm_processor_kwargs": video_kwargs,
                })

        outputs = self.llm.generate(requests, self.sampling_params)
        self._update_peak_vram()

        results: list[ChunkResult] = []
        for chunk, out in zip(chunks, outputs):
            raw_text = out.outputs[0].text.strip() if out.outputs else ""
            prompt_tokens, completion_tokens = _token_counts(out)
            chunk_event_type, description = parse_chunk_response(raw_text, job.event_type)
            results.append(
                ChunkResult(
                    chunk_index=chunk.chunk_index,
                    start_s=chunk.start_s,
                    end_s=chunk.end_s,
                    event_type=chunk_event_type,
                    description=description or "No description generated.",
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )
            )
        return results

    def summarize_groups(
        self,
        groups: list[list[ChunkResult]],
        zone_id: Optional[str] = None,
    ) -> list[tuple[str, int, int]]:
        """Summarize multiple merged chunk groups in one vLLM batch.

        Returns ``(summary_text, prompt_tokens, completion_tokens)`` per group.
        """
        if not groups:
            return []

        requests = []
        for group in groups:
            system_prompt, user_prompt = build_summary_prompts(
                event_type=group[0].event_type,
                descriptions=[c.description for c in group],
                start_s=group[0].start_s,
                end_s=group[-1].end_s,
                zone_id=zone_id,
            )
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            requests.append({"prompt": prompt})

        outputs = self.llm.generate(requests, self.sampling_params)
        self._update_peak_vram()

        summaries: list[tuple[str, int, int]] = []
        for group, out in zip(groups, outputs):
            raw_text = out.outputs[0].text.strip() if out.outputs else ""
            prompt_tokens, completion_tokens = _token_counts(out)
            cleaned = clean_model_text(raw_text) or group[0].description
            summaries.append((cleaned, prompt_tokens, completion_tokens))
        return summaries
