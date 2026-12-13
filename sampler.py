from dataclasses import dataclass
from pathlib import Path

import cv2
from PIL import Image

DEFAULT_SAMPLE_FPS = 5.0


@dataclass
class VideoChunk:
    chunk_index: int
    start_sec: float
    end_sec: float
    frames: list[Image.Image]


def resize_frame(frame_bgr, max_side: int = 448, multiple: int = 28) -> Image.Image:
    """Resize BGR frame so longest side <= 448px and both dims are multiples of 28."""
    h, w = frame_bgr.shape[:2]
    scale = min(1.0, max_side / max(w, h))
    new_w = max(multiple, min(max_side, round((w * scale) / multiple) * multiple))
    new_h = max(multiple, min(max_side, round((h * scale) / multiple) * multiple))

    if (new_w, new_h) != (w, h):
        frame_bgr = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))


def sample_video(
    video_path: str | Path,
    sample_fps: float = DEFAULT_SAMPLE_FPS,
    max_side: int = 448,
    multiple: int = 28,
) -> tuple[list[VideoChunk], dict]:
    """Split video (<=6s -> 1 chunk, else 3s chunks) and sample each chunk uniformly at 5 FPS."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if video_fps <= 0 or total_frames <= 0:
        cap.release()
        raise RuntimeError(f"Invalid video metadata for: {video_path}")

    duration = total_frames / video_fps

    # 1 chunk if duration <= 6s, otherwise 3-second chunks.
    if duration <= 6.0:
        boundaries = [(0.0, round(duration, 3))]
    else:
        boundaries = []
        t = 0.0
        while t < duration - 1e-3:
            boundaries.append((round(t, 3), round(min(t + 3.0, duration), 3)))
            t += 3.0

    chunks: list[VideoChunk] = []
    for idx, (start_sec, end_sec) in enumerate(boundaries):
        start_f = min(total_frames - 1, int(round(start_sec * video_fps)))
        end_f = min(total_frames - 1, max(start_f, int(round(end_sec * video_fps)) - 1))
        n_frames = min(max(1, int(round((end_sec - start_sec) * sample_fps))), end_f - start_f + 1)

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
            chunks.append(VideoChunk(idx, start_sec, end_sec, frames))

    cap.release()
    if not chunks:
        raise RuntimeError(f"No frames could be decoded from: {video_path}")

    w, h = chunks[0].frames[0].size
    metadata = {
        "video_path": str(video_path),
        "duration_sec": round(duration, 3),
        "source_fps": round(video_fps, 3),
        "sample_fps": sample_fps,
        "resized_resolution": [w, h],
        "num_chunks": len(chunks),
    }
    return chunks, metadata
