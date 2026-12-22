"""Pydantic v2 contracts and parsing/validation helpers matching VLM-worker."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import PurePosixPath
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

VIDEO_EXTENSIONS = frozenset({".mp4", ".avi", ".mkv", ".mov"})
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)
_LABEL_RE = re.compile(r"^\s*(description|summary|answer|output)\s*:\s*", re.IGNORECASE)
_TIMESTAMP_RE = re.compile(r"^\s*\[\s*\d+(\.\d+)?\s*s?\s*-\s*\d+(\.\d+)?\s*s?\s*\]\s*")
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")


# --------------------------------------------------------------------------- Enums
class EventType(str, Enum):
    """Detected event category (matches VLM-worker Layer 2 contract)."""

    FIGHT = "fight"
    FALL = "fall"
    NORMAL_SCENE = "normal_scene"


class OutputStatus(str, Enum):
    """Terminal status of a job inside VLMOutput."""

    OK = "ok"
    ERROR = "error"


class ResponseType(str, Enum):
    """Explicit response classification in published VLMOutput."""

    OK = "ok"
    DOMAIN_ERROR = "domain_error"
    INFRA_ERROR = "infra_error"


_EVENT_TYPE_ALIASES: dict[str, EventType] = {
    "fight": EventType.FIGHT,
    "fall": EventType.FALL,
    "normal_scene": EventType.NORMAL_SCENE,
    "normal": EventType.NORMAL_SCENE,
}


# --------------------------------------------------------------------------- Exceptions
class PoisonMessageError(ValueError):
    """Malformed JSON, non-object payload, or missing/empty event_id."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class DomainError(Exception):
    """Permanent job error that maps to a status='error', response_type='domain_error' output."""

    def __init__(
        self,
        event_id: str,
        reason: str,
        *,
        raw_data: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(reason)
        self.event_id = event_id
        self.reason = reason
        self.raw_data = raw_data or {}


class InputContractError(DomainError):
    """Input JSON has a valid event_id but violates the VLMInput schema."""

    def __init__(
        self,
        event_id: str,
        reason: str,
        field_errors: list[str],
        *,
        raw_data: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(event_id, reason, raw_data=raw_data)
        self.field_errors = field_errors


class MediaDomainError(DomainError):
    """Missing, unreadable, unsafe, or corrupt clip/image media."""


# --------------------------------------------------------------------------- Input Contract
def check_path_syntax(path: str, allowed_exts: frozenset[str], kind: str) -> str:
    """Syntax-only path guard (no disk I/O): non-empty, no '..', allowed extension."""
    if not isinstance(path, str) or not path.strip():
        raise ValueError(f"{kind} path must be a non-empty string")
    if "\x00" in path:
        raise ValueError(f"{kind} path contains a NUL byte")
    normalized = path.strip().replace("\\", "/")
    if ".." in PurePosixPath(normalized).parts:
        raise ValueError(f"{kind} path must not contain '..' traversal: {path!r}")
    ext = PurePosixPath(normalized).suffix.lower()
    if ext not in allowed_exts:
        allowed = ", ".join(sorted(allowed_exts))
        raise ValueError(
            f"{kind} path has unsupported extension {ext or '(none)'!r}; allowed: {allowed}"
        )
    return path.strip()


class VLMInput(BaseModel):
    """Validated event detector job input matching VLM-worker Layer 2 contract."""

    model_config = ConfigDict(frozen=True, extra="ignore", str_strip_whitespace=True)

    event_id: str = Field(min_length=1)
    event_type: EventType
    is_fight: bool
    is_fall: bool
    clip_path: Optional[str] = None
    frame_paths: list[str] = Field(default_factory=list)
    zone_id: Optional[str] = None
    max_frames: Optional[int] = Field(default=None, gt=0)

    @field_validator("frame_paths", mode="before")
    @classmethod
    def _none_frame_paths_to_empty(cls, value: Any) -> Any:
        return [] if value is None else value

    @field_validator("clip_path", "zone_id", mode="before")
    @classmethod
    def _blank_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("clip_path")
    @classmethod
    def _check_clip_path(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        return check_path_syntax(value, VIDEO_EXTENSIONS, "clip")

    @field_validator("frame_paths")
    @classmethod
    def _check_frame_paths(cls, value: list[str]) -> list[str]:
        return [check_path_syntax(p, IMAGE_EXTENSIONS, "frame") for p in value]

    @model_validator(mode="after")
    def _check_media_route(self) -> "VLMInput":
        if self.event_type in (EventType.FIGHT, EventType.FALL):
            if not self.clip_path:
                raise ValueError(
                    f"event_type '{self.event_type.value}' requires a non-empty clip_path"
                )
        elif not self.clip_path and not self.frame_paths:
            raise ValueError(
                "event_type 'normal_scene' requires a non-empty clip_path or frame_paths"
            )
        return self


def _format_validation_error(err: dict[str, Any]) -> str:
    loc = ".".join(str(part) for part in err.get("loc", ())) or "body"
    msg = err.get("msg", "invalid value")
    if msg.startswith("Value error, "):
        msg = msg[len("Value error, ") :]
    return f"{loc}: {msg}"


def validate_vlm_input(raw: VLMInput | dict[str, Any] | str | bytes) -> VLMInput:
    """Validate an incoming event detector payload using VLM-worker Layer 2 rules."""
    if isinstance(raw, VLMInput):
        return raw

    if isinstance(raw, dict):
        raw_bytes = json.dumps(raw, ensure_ascii=False).encode("utf-8")
        data = raw
    else:
        raw_bytes = raw.encode("utf-8") if isinstance(raw, str) else raw
        if not isinstance(raw_bytes, (bytes, bytearray)) or not raw_bytes.strip():
            raise PoisonMessageError("Invalid JSON: empty message body")
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise PoisonMessageError(f"Invalid UTF-8 in message body: {exc}") from exc
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise PoisonMessageError(
                f"Invalid JSON: {exc.msg} (line {exc.lineno}, column {exc.colno})"
            ) from exc
        if not isinstance(data, dict):
            raise PoisonMessageError(
                f"Invalid JSON: expected an object, got {type(data).__name__}"
            )

    event_id = data.get("event_id")
    if not isinstance(event_id, str) or not event_id.strip():
        raise PoisonMessageError("Missing event_id: a non-empty string event_id is required")
    event_id = event_id.strip()

    try:
        return VLMInput.model_validate_json(raw_bytes, strict=True)
    except ValidationError as exc:
        field_errors = [_format_validation_error(err) for err in exc.errors()]
        reason = "Input contract violation: " + "; ".join(field_errors)
        raise InputContractError(event_id, reason, field_errors, raw_data=data) from exc


def salvage_echo_fields(raw: dict[str, Any]) -> tuple[EventType, Optional[str]]:
    """Best-effort echo of event_type / zone_id for a contract-error result."""
    event_type = EventType.NORMAL_SCENE
    value = raw.get("event_type")
    if isinstance(value, str):
        try:
            event_type = EventType(value.strip().lower())
        except ValueError:
            event_type = EventType.NORMAL_SCENE
    zone = raw.get("zone_id")
    zone_id = zone.strip() if isinstance(zone, str) and zone.strip() else None
    return event_type, zone_id


# --------------------------------------------------------------------------- Output Contract
class _FrozenOut(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class SegmentSummary(_FrozenOut):
    group_index: int = Field(ge=0)
    event_type: EventType
    start_s: Optional[float] = Field(default=None, ge=0)
    end_s: Optional[float] = Field(default=None, ge=0)
    chunk_count: int = Field(ge=1)
    summary_text: str = Field(min_length=1)
    was_summarized_by_llm: bool


class ChunkSummary(_FrozenOut):
    chunk_index: int = Field(ge=0)
    group_index: int = Field(ge=0)
    event_type: EventType
    start_s: Optional[float] = Field(default=None, ge=0)
    end_s: Optional[float] = Field(default=None, ge=0)
    description: str = Field(min_length=1)


class ProcessingMetadata(_FrozenOut):
    vision_provider: str
    vision_model: str
    summary_provider: str
    summary_model: str
    prompt_version: str
    clip_duration_s: Optional[float] = Field(default=None, ge=0)
    total_chunks: int = Field(ge=0)
    merged_groups: int = Field(ge=0)
    merge_threshold: float = Field(ge=0)
    total_prompt_tokens: int = Field(ge=0)
    total_completion_tokens: int = Field(ge=0)
    total_latency_ms: float = Field(ge=0)
    total_estimated_cost_usd: float = Field(ge=0)
    processed_at_utc: str


class VLMOutput(_FrozenOut):
    """Exact published VLM-worker result schema (matches docs/VLM_CONTRACT.md section 2.A)."""

    event_id: str = Field(min_length=1)
    event_type: EventType
    zone_id: Optional[str] = None
    is_fight: bool
    is_fall: bool
    status: OutputStatus
    response_type: ResponseType
    description: Optional[str] = None
    segments: list[SegmentSummary] = Field(default_factory=list)
    chunks: list[ChunkSummary] = Field(default_factory=list)
    model_version: str
    error: Optional[str] = None
    metadata: ProcessingMetadata


# --------------------------------------------------------------------------- Internal DTOs
@dataclass(frozen=True)
class ChunkResult:
    """Internal per-chunk Pass 1 output (carries token telemetry between stages)."""

    chunk_index: int
    start_s: Optional[float]
    end_s: Optional[float]
    event_type: EventType
    description: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


# --------------------------------------------------------------------------- Text & Formatting Helpers
def split_thinking(content: str, reasoning: Optional[str] = None) -> tuple[Optional[str], str]:
    """Separate <think>...</think> reasoning traces from the final answer."""
    thinking_parts: list[str] = []
    if reasoning and reasoning.strip():
        thinking_parts.append(reasoning.strip())
    text = content or ""
    for match in _THINK_RE.findall(text):
        if match.strip():
            thinking_parts.append(match.strip())
    text = _THINK_RE.sub("", text)
    if "</think>" in text.lower():
        idx = text.lower().rfind("</think>")
        head, text = text[:idx], text[idx + len("</think>") :]
        if head.strip():
            thinking_parts.append(head.strip())
    thinking = "\n".join(thinking_parts) if thinking_parts else None
    return thinking, text.strip()


def clean_model_text(raw_text: str) -> str:
    """Strip leftover reasoning, labels, markdown, bullets, quotes, and model timestamps."""
    _, text = split_thinking(raw_text or "")
    lines = []
    for line in text.splitlines():
        line = _BULLET_RE.sub("", line)
        line = line.replace("**", "").replace("__", "").strip().lstrip("#").strip()
        if line:
            lines.append(line)
    text = " ".join(lines)
    text = _LABEL_RE.sub("", text)
    text = _TIMESTAMP_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'`":
        text = text[1:-1].strip()
    return text


def normalize_chunk_event_type(raw_value: object, default: EventType) -> EventType:
    """Map a model-emitted event_type string to EventType, falling back to default."""
    if not isinstance(raw_value, str):
        return default
    return _EVENT_TYPE_ALIASES.get(raw_value.strip().lower(), default)


def parse_chunk_response(raw_text: str, default_event_type: EventType) -> tuple[EventType, str]:
    """Parse Pass 1 JSON {'event_type', 'description'} with graceful plain-text fallback."""
    _, text = split_thinking(raw_text or "")
    stripped = _FENCE_RE.sub("", text.strip()).strip()
    data = None
    if stripped.startswith("{"):
        try:
            data = json.loads(stripped)
        except ValueError:
            data = None
    if data is None:
        match = _JSON_OBJ_RE.search(stripped)
        if match:
            try:
                data = json.loads(match.group(0))
            except ValueError:
                data = None

    if isinstance(data, dict) and ("description" in data or "event_type" in data):
        event_type = normalize_chunk_event_type(data.get("event_type"), default_event_type)
        raw_desc = data.get("description")
        description = clean_model_text(str(raw_desc)) if raw_desc is not None else ""
        return event_type, description

    return default_event_type, clean_model_text(raw_text)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def short_model_name(model: str) -> str:
    return (model or "unknown").rstrip("/").split("/")[-1].lower()


def build_model_version(vision_model: str, summary_model: str, prompt_version: str) -> str:
    vision, summary = short_model_name(vision_model), short_model_name(summary_model)
    models = vision if vision == summary else f"{vision}+{summary}"
    return f"{models}:{prompt_version}"


def format_time_range(start_s: Optional[float], end_s: Optional[float]) -> str:
    if start_s is None or end_s is None:
        return ""
    return f"[{start_s:.1f}s - {end_s:.1f}s]"


def format_timestamped_description(segments: list[SegmentSummary]) -> str:
    lines = []
    for seg in segments:
        prefix = format_time_range(seg.start_s, seg.end_s)
        lines.append(f"{prefix} {seg.summary_text}" if prefix else seg.summary_text)
    return "\n".join(lines)


# --------------------------------------------------------------------------- Output Validator
def validate_output(
    output: VLMOutput,
    expected_event_id: str,
    expected_event_type: Optional[EventType] = None,
) -> VLMOutput:
    """Enforce VLM-worker Layer 11 invariants; return safe error fallback on violation."""
    try:
        _check_status_invariants(output, expected_event_id, expected_event_type)
        output.model_dump_json()
        return output
    except ValueError as exc:
        return VLMOutput(
            event_id=expected_event_id,
            event_type=expected_event_type or output.event_type,
            zone_id=output.zone_id,
            is_fight=False,
            is_fall=False,
            status=OutputStatus.ERROR,
            response_type=ResponseType.DOMAIN_ERROR,
            description=None,
            segments=[],
            chunks=[],
            model_version=output.model_version.strip() or "unknown",
            error=f"Internal output contract violation: {exc}",
            metadata=output.metadata,
        )


def _check_status_invariants(
    output: VLMOutput,
    expected_event_id: str,
    expected_event_type: Optional[EventType],
) -> None:
    if output.event_id != expected_event_id:
        raise ValueError(
            f"event_id mismatch (output={output.event_id!r}, input={expected_event_id!r})"
        )
    if expected_event_type is not None and output.event_type != expected_event_type:
        raise ValueError(
            f"event_type mismatch (output={output.event_type.value}, input={expected_event_type.value})"
        )
    if not output.model_version or not output.model_version.strip():
        raise ValueError("model_version is empty")
    expected_status = OutputStatus.OK if output.response_type is ResponseType.OK else OutputStatus.ERROR
    if output.status is not expected_status:
        raise ValueError(
            f"response_type={output.response_type.value} does not match status={output.status.value}"
        )

    meta = output.metadata
    for name in ("total_latency_ms", "total_estimated_cost_usd", "merge_threshold"):
        value = getattr(meta, name)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"metadata.{name} must be a finite number >= 0")

    if output.status is OutputStatus.OK:
        if not output.description or not output.description.strip():
            raise ValueError("status=ok requires a non-empty description")
        if not output.segments:
            raise ValueError("status=ok requires non-empty segments")
        if not output.chunks:
            raise ValueError("status=ok requires non-empty chunks")
        if output.error is not None:
            raise ValueError("status=ok requires error=null")
        for pos, seg in enumerate(output.segments):
            if seg.group_index != pos:
                raise ValueError(
                    f"segments must be ordered by group_index (position {pos} has {seg.group_index})"
                )
            if seg.start_s is not None and seg.end_s is not None and seg.end_s < seg.start_s:
                raise ValueError(f"segment {pos} ends before it starts")
        indices = [c.chunk_index for c in output.chunks]
        if indices != sorted(set(indices)):
            raise ValueError("chunks must have unique, ascending chunk_index values")
        for chunk in output.chunks:
            if chunk.group_index >= len(output.segments):
                raise ValueError(
                    f"chunk {chunk.chunk_index} references missing group {chunk.group_index}"
                )
        if sum(s.chunk_count for s in output.segments) != len(output.chunks):
            raise ValueError("sum of segments[].chunk_count must equal len(chunks)")
        if meta.total_chunks != len(output.chunks) or meta.merged_groups != len(output.segments):
            raise ValueError("metadata.total_chunks/merged_groups disagree with chunks/segments")
    else:
        if output.description is not None:
            raise ValueError("status=error requires description=null")
        if output.segments or output.chunks:
            raise ValueError("status=error requires empty segments and chunks")
        if output.is_fight or output.is_fall:
            raise ValueError("status=error requires is_fight=false and is_fall=false")
        if not output.error or not output.error.strip():
            raise ValueError("status=error requires a non-empty error")
