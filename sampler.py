"""Media loading, 3-second video chunking, and image-set sampling (aligned with VLM-worker)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PIL import Image, UnidentifiedImageError

from schemas import MediaDomainError, VLMInput

DEFAULT_SAMPLE_FPS = 5.0
DEFAULT_CHUNK_DURATION_S = 3.0
DEFAULT_MIN_TAIL_CHUNK_S = 0.5
DEFAULT_MAX_SIDE = 448
DEFAULT_MAX_FRAMES = 16
MAX_FRAMES_PER_CHUNK = 32
_EPS = 1e-6


@dataclass
class MediaChunk:
    chunk_index: int
    start_s: Optional[float]
    end_s: Optional[float]
    frames: list[Image.Image]

    @property
    def is_image_set(self) -> bool:
        return self.start_s is None and self.end_s is None


def build_time_windows(
    duration_s: float,
    chunk_duration_s: float = DEFAULT_CHUNK_DURATION_S,
    min_tail_chunk_s: float = DEFAULT_MIN_TAIL_CHUNK_S,
) -> list[tuple[float, float]]:
    """Plan fixed 3s windows; a tail shorter than min_tail_chunk_s merges into the previous window."""
    if duration_s <= 0:
        return []
    full = int(math.floor(duration_s / chunk_duration_s + _EPS))
    if full == 0:
        return [(0.0, round(duration_s, 3))]
    windows = [
        (round(i * chunk_duration_s, 3), round((i + 1) * chunk_duration_s, 3))
        for i in range(full)
    ]
    remainder = duration_s - full * chunk_duration_s
    if remainder >= min_tail_chunk_s - _EPS and remainder > _EPS:
        windows.append((windows[-1][1], round(duration_s, 3)))
    elif remainder > _EPS:
        windows[-1] = (windows[-1][0], round(duration_s, 3))
    return windows


def uniform_indices(count: int, limit: int) -> list[int]:
    """Pick ``limit`` evenly spread indices out of ``count`` (always keeps first and last)."""
    if count <= limit:
        return list(range(count))
    if limit == 1:
        return [0]
    return sorted({round(i * (count - 1) / (limit - 1)) for i in range(limit)})


def resize_pil_image(
    img: Image.Image,
    max_side: int = DEFAULT_MAX_SIDE,
    multiple: int = 28,
) -> Image.Image:
    """Convert to RGB and resize so longest side <= max_side and dims are multiples of ``multiple``."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    scale = min(1.0, max_side / max(w, h))
    new_w = max(multiple, min(max_side, round((w * scale) / multiple) * multiple))
    new_h = max(multiple, min(max_side, round((h * scale) / multiple) * multiple))
    if (new_w, new_h) != (w, h):
        rgb = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return rgb


def resize_frame(
    frame_bgr,
    max_side: int = DEFAULT_MAX_SIDE,
    multiple: int = 28,
) -> Image.Image:
    """Resize BGR frame so longest side <= max_side and both dims are multiples of ``multiple``."""
    import cv2

    h, w = frame_bgr.shape[:2]
    scale = min(1.0, max_side / max(w, h))
    new_w = max(multiple, min(max_side, round((w * scale) / multiple) * multiple))
    new_h = max(multiple, min(max_side, round((h * scale) / multiple) * multiple))

    if (new_w, new_h) != (w, h):
        frame_bgr = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))


def resolve_media_path(
    raw_path: str,
    event_id: str,
    media_root: Optional[str | Path] = None,
) -> Path:
    """Resolve and verify a clip or image file path (mirrors VLM-worker Layer 3 guards)."""
    candidate = Path(raw_path.replace("\\", "/")).expanduser()
    if media_root is not None:
        root = Path(media_root).expanduser().resolve()
        if not candidate.is_absolute():
            candidate = root / candidate
        try:
            resolved = candidate.resolve(strict=False)
        except (OSError, RuntimeError) as exc:
            raise MediaDomainError(event_id, f"Cannot resolve path: {raw_path} ({exc})") from exc
        if resolved != root and root not in resolved.parents:
            raise MediaDomainError(event_id, f"Path outside storage root: {raw_path}")
    else:
        try:
            resolved = candidate.resolve(strict=False)
        except (OSError, RuntimeError) as exc:
            raise MediaDomainError(event_id, f"Cannot resolve path: {raw_path} ({exc})") from exc

    if not resolved.exists():
        raise MediaDomainError(event_id, f"File not found: {resolved}")
    if not resolved.is_file():
        raise MediaDomainError(event_id, f"Not a regular file: {resolved}")
    if resolved.stat().st_size == 0:
        raise MediaDomainError(event_id, f"Empty file (0 bytes): {resolved}")
    try:
        with resolved.open("rb") as handle:
            handle.read(1)
    except OSError as exc:
        raise MediaDomainError(event_id, f"File not readable: {resolved} ({exc})") from exc
    return resolved


def sample_video(
    video_path: str | Path,
    event_id: str = "",
    sample_fps: float = DEFAULT_SAMPLE_FPS,
    max_side: int = DEFAULT_MAX_SIDE,
    multiple: int = 28,
    chunk_duration_s: float = DEFAULT_CHUNK_DURATION_S,
    min_tail_chunk_s: float = DEFAULT_MIN_TAIL_CHUNK_S,
    max_frames_per_chunk: int = MAX_FRAMES_PER_CHUNK,
) -> tuple[list[MediaChunk], float]:
    """Split video into 3s chunks and sample each chunk uniformly at ``sample_fps``."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise MediaDomainError(event_id, f"Could not open video clip: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if video_fps <= 0 or total_frames <= 0:
        cap.release()
        raise MediaDomainError(event_id, f"Corrupt video clip (invalid metadata): {video_path}")

    duration_s = round(total_frames / video_fps, 3)
    boundaries = build_time_windows(
        duration_s, chunk_duration_s=chunk_duration_s, min_tail_chunk_s=min_tail_chunk_s
    )

    chunks: list[MediaChunk] = []
    for start_s, end_s in boundaries:
        start_f = min(total_frames - 1, int(round(start_s * video_fps)))
        end_f = min(total_frames - 1, max(start_f, int(round(end_s * video_fps)) - 1))
        target_frames = max(1, int(round((end_s - start_s) * sample_fps)))
        n_frames = min(target_frames, end_f - start_f + 1, max_frames_per_chunk)

        if n_frames == 1:
            indices = [(start_f + end_f) // 2]
        else:
            indices = [
                start_f + round(i * (end_f - start_f) / (n_frames - 1))
                for i in range(n_frames)
            ]

        frames: list[Image.Image] = []
        for f_idx in dict.fromkeys(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, frame_bgr = cap.read()
            if ok:
                frames.append(resize_frame(frame_bgr, max_side=max_side, multiple=multiple))

        if frames:
            chunks.append(MediaChunk(len(chunks), start_s, end_s, frames))

    cap.release()
    if not chunks:
        raise MediaDomainError(event_id, f"No decodable frames in clip: {video_path}")

    return chunks, duration_s


def sample_image_set(
    frame_paths: list[Path],
    event_id: str = "",
    max_frames: Optional[int] = None,
    default_max_frames: int = DEFAULT_MAX_FRAMES,
    max_side: int = DEFAULT_MAX_SIDE,
    multiple: int = 28,
    max_frames_per_chunk: int = MAX_FRAMES_PER_CHUNK,
) -> list[MediaChunk]:
    """Load and uniformly cap pre-extracted images into one untimed MediaChunk."""
    if not frame_paths:
        raise MediaDomainError(event_id, "No frame_paths to load")

    limit = min(max_frames or default_max_frames, max_frames_per_chunk)
    selected_paths = [frame_paths[i] for i in uniform_indices(len(frame_paths), limit)]

    frames: list[Image.Image] = []
    for path in selected_paths:
        try:
            with Image.open(path) as img:
                img.load()
                frames.append(resize_pil_image(img, max_side=max_side, multiple=multiple))
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise MediaDomainError(event_id, f"Image decode error: {path} ({exc})") from exc

    if not frames:
        raise MediaDomainError(event_id, "No decodable frames in frame_paths")

    return [MediaChunk(chunk_index=0, start_s=None, end_s=None, frames=frames)]


def sample_job_media(
    job: VLMInput,
    *,
    media_root: Optional[str | Path] = None,
    sample_fps: float = DEFAULT_SAMPLE_FPS,
    max_side: int = DEFAULT_MAX_SIDE,
    multiple: int = 28,
    default_max_frames: int = DEFAULT_MAX_FRAMES,
) -> tuple[list[MediaChunk], Optional[float]]:
    """Route a validated VLMInput to video chunking or image-set sampling.

    Matches VLM-worker Layer 3/4 precedence: ``clip_path`` wins over ``frame_paths``.
    """
    if job.clip_path:
        resolved = resolve_media_path(job.clip_path, job.event_id, media_root=media_root)
        return sample_video(
            resolved,
            event_id=job.event_id,
            sample_fps=sample_fps,
            max_side=max_side,
            multiple=multiple,
        )

    resolved_paths = [
        resolve_media_path(raw_path, job.event_id, media_root=media_root)
        for raw_path in job.frame_paths
    ]
    chunks = sample_image_set(
        resolved_paths,
        event_id=job.event_id,
        max_frames=job.max_frames,
        default_max_frames=default_max_frames,
        max_side=max_side,
        multiple=multiple,
    )
    return chunks, None
