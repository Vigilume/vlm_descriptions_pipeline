"""Pydantic data models and JSON parsing helper for pipeline outputs."""

import json
import re
from typing import Literal, Optional

from pydantic import BaseModel


class ChunkDescription(BaseModel):
    start_sec: float
    end_sec: float
    event_type: Literal["fight", "normal"]
    description: str
    reasoning: str
    thinking: Optional[str] = None


class MergedEvent(BaseModel):
    start_sec: float
    end_sec: float
    event_type: Literal["fight", "normal"]
    description: str
    reasoning: str
    merged_chunk_count: int


class PipelineReport(BaseModel):
    video_metadata: dict
    model_id: str
    bert_score_threshold: float
    raw_chunks: list[ChunkDescription]
    merged_events: list[MergedEvent]
    latency_sec: dict[str, float]
    peak_gpu_vram_gb: float


def split_thinking(raw_text: str) -> tuple[Optional[str], str]:
    """Separate optional <think>...</think> reasoning from the final answer text."""
    text = raw_text.strip()
    if "</think>" in text:
        think_part, answer_part = text.split("</think>", 1)
        thinking = think_part.replace("<think>", "").strip() or None
        return thinking, answer_part.strip()
    return None, text


def parse_chunk_json(raw_text: str, start_sec: float, end_sec: float) -> ChunkDescription:
    """Extract JSON from the VLM response (ignoring <think> tags) and validate it."""
    thinking, answer = split_thinking(raw_text)
    match = re.search(r"\{.*\}", answer, flags=re.DOTALL)
    data = json.loads(match.group(0) if match else answer)

    raw_type = str(data.get("event_type", "")).strip().lower()
    event_type: Literal["fight", "normal"] = "fight" if raw_type == "fight" else "normal"

    return ChunkDescription(
        start_sec=round(start_sec, 3),
        end_sec=round(end_sec, 3),
        event_type=event_type,
        description=str(data.get("description", "")).strip() or answer,
        reasoning=str(data.get("reasoning", "")).strip() or f"Classified as {event_type}.",
        thinking=thinking,
    )
