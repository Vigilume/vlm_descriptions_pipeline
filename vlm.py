"""vLLM wrapper for Qwen4 / Qwen3-VL / Qwen2.5-VL video captioning and summarization."""

import os
import time

import torch
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

from prompts import CAPTION_PROMPT, SUMMARIZE_PROMPT
from sampler import VideoChunk
from schemas import ChunkDescription, parse_chunk_json, split_thinking

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

DEFAULT_MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"


def get_gpu_used_gb() -> float:
    """Measure total GPU VRAM used (works even when vLLM spawns a worker subprocess)."""
    if not torch.cuda.is_available():
        return 0.0
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    return round((total_bytes - free_bytes) / 1024**3, 3)


class QwenVLM:
    """Loads Qwen4 / Qwen3-VL / Qwen2.5-VL with vLLM for batched captioning and summarization."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        enable_thinking: bool = True,
        gpu_memory_utilization: float = 0.90,
        max_model_len: int = 16384,
    ) -> None:
        self.model_id = model_id
        self.enable_thinking = enable_thinking
        t0 = time.perf_counter()

        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        image_proc = getattr(self.processor, "image_processor", None)
        self.patch_size = getattr(image_proc, "patch_size", 16)
        merge_size = getattr(image_proc, "merge_size", 2)
        self.spatial_multiple = self.patch_size * merge_size  # 32 for Qwen4/Qwen3-VL, 28 for Qwen2.5-VL

        self.llm = LLM(
            model=model_id,
            trust_remote_code=True,
            dtype="bfloat16",
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            limit_mm_per_prompt={"video": 1},
            enforce_eager=True,
        )

        # Thinking mode needs extra token budget and non-zero temperature to avoid repetition loops.
        if enable_thinking:
            self.sampling_params = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=2048)
        else:
            self.sampling_params = SamplingParams(temperature=0.0, max_tokens=384)

        self.model_load_sec = time.perf_counter() - t0
        self.peak_gpu_vram_gb = get_gpu_used_gb()

    def _update_peak_vram(self) -> None:
        self.peak_gpu_vram_gb = max(self.peak_gpu_vram_gb, get_gpu_used_gb())

    def _render_prompt(self, messages: list) -> str:
        return self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
        )

    def caption_chunks(self, chunks: list[VideoChunk], sample_fps: float) -> list[ChunkDescription]:
        """Caption all video chunks in one vLLM batch and parse each into ChunkDescription."""
        requests = []
        for chunk in chunks:
            frames = chunk.frames if len(chunk.frames) >= 2 else [chunk.frames[0], chunk.frames[0]]
            w, h = frames[0].size
            messages = [{
                "role": "user",
                "content": [
                    {"type": "video", "video": frames, "fps": sample_fps, "resized_width": w, "resized_height": h},
                    {"type": "text", "text": CAPTION_PROMPT.format(start_sec=chunk.start_sec, end_sec=chunk.end_sec)},
                ],
            }]
            prompt = self._render_prompt(messages)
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

        results: list[ChunkDescription] = []
        for chunk, out in zip(chunks, outputs):
            raw_text = out.outputs[0].text.strip()
            try:
                results.append(parse_chunk_json(raw_text, chunk.start_sec, chunk.end_sec))
            except Exception as exc:
                thinking, answer = split_thinking(raw_text)
                results.append(
                    ChunkDescription(
                        start_sec=chunk.start_sec,
                        end_sec=chunk.end_sec,
                        event_type="normal",
                        description=answer or "No description generated.",
                        reasoning=f"JSON parse fallback: {exc}",
                        thinking=thinking,
                    )
                )
        return results

    def summarize_groups(self, groups: list[list[ChunkDescription]]) -> list[str]:
        """Summarize multiple merged chunk groups in one vLLM batch."""
        if not groups:
            return []

        requests = []
        for group in groups:
            segments = "\n".join(f"{c.start_sec:.2f}-{c.end_sec:.2f}s: {c.description}" for c in group)
            messages = [{
                "role": "user",
                "content": SUMMARIZE_PROMPT.format(
                    event_type=group[0].event_type,
                    start_sec=group[0].start_sec,
                    end_sec=group[-1].end_sec,
                    segments=segments,
                ),
            }]
            requests.append({"prompt": self._render_prompt(messages)})

        outputs = self.llm.generate(requests, self.sampling_params)
        self._update_peak_vram()
        return [split_thinking(out.outputs[0].text)[1] for out in outputs]
