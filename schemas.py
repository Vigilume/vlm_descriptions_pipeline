"""Pydantic data models and JSON parsing helper for pipeline outputs."""

import json
import re
from typing import Literal

from pydantic import BaseModel


class ChunkDescription(BaseModel):
    start_sec: float
    end_sec: float
    event_type: Literal["fight", "normal"]
    description: str
    reasoning: str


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


def parse_chunk_json(raw_text: str, start_sec: float, end_sec: float) -> ChunkDescription:
    """Extract JSON from the VLM response and validate it as a ChunkDescription."""
    match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
    data = json.loads(match.group(0) if match else raw_text)

    raw_type = str(data.get("event_type", "")).strip().lower()
    event_type: Literal["fight", "normal"] = "fight" if raw_type == "fight" else "normal"

    return ChunkDescription(
        start_sec=round(start_sec, 3),
        end_sec=round(end_sec, 3),
        event_type=event_type,
        description=str(data.get("description", "")).strip() or raw_text.strip(),
        reasoning=str(data.get("reasoning", "")).strip() or f"Classified as {event_type}.",
    )
