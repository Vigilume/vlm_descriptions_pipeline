"""Prompt templates for CCTV surveillance captioning and summarization (aligned with VLM-worker)."""
from __future__ import annotations

from typing import Optional

from schemas import EventType

PROMPT_VERSION = "v2"

FIXED_VISION_SYSTEM_PROMPT = (
    "You are a security video analyst for an intelligent surveillance system. "
    "You receive a short sequence of frames sampled in chronological order "
    "from one continuous CCTV segment of roughly three seconds.\n"
    "Rules:\n"
    "1. Describe only what is visible in the frames. Do not guess identities, names, intentions or anything "
    "outside the frames.\n"
    "2. Refer to people neutrally (for example 'a person in a red jacket').\n"
    "3. Focus on actions, movements and interactions, and how they change across the frames.\n"
    "4. Write the description as 1 to 3 short factual sentences in plain English. No lists, no markdown, "
    "no timestamps, no frame numbers.\n"
    "5. Classify this specific segment's event_type based ONLY on what is visibly happening in these frames, "
    "not what might happen before or after.\n"
    '6. Return ONLY valid JSON with keys "event_type" and "description" and no extra text.'
)

FIXED_SUMMARY_SYSTEM_PROMPT = (
    "You are a security incident report writer for an intelligent surveillance system. "
    "You receive several short factual descriptions of consecutive CCTV segments that show one continuous "
    "activity. Merge them into one concise summary.\n"
    "Rules:\n"
    "1. Use only facts present in the descriptions. Do not add new details or speculation.\n"
    "2. Remove duplicate or repeated details and keep the chronological order of what happened.\n"
    "3. Write 1 to 2 sentences in plain English. No lists, no markdown, no timestamps, no segment numbers."
)


def _zone_line(zone_id: Optional[str]) -> str:
    return f"Camera zone: {zone_id}.\n" if zone_id else ""


def build_chunk_prompts(
    event_type: EventType, zone_id: Optional[str] = None
) -> tuple[str, str]:
    """Return (system_prompt, user_prompt) for Pass 1 chunk description."""
    prefix = _zone_line(zone_id)

    if event_type is EventType.FIGHT:
        user_prompt = (
            prefix
            + "The upstream detector flagged a possible fight somewhere in this clip. "
            "Describe what the people in these frames are doing to each other: any pushing, hitting, kicking, "
            "grabbing, chasing or attempts to separate them, and how many people are involved. "
            'Set event_type to "fight" ONLY if clear physical violence or altercation is visible in these '
            'frames (punching, kicking, hitting, grappling, pushing, brawling); otherwise set event_type to '
            '"normal_scene" and describe the normal activity briefly.\n'
            'Return JSON: {"event_type": "fight" or "normal_scene", "description": "..."}'
        )
    elif event_type is EventType.FALL:
        user_prompt = (
            prefix
            + "The upstream detector flagged a possible fall somewhere in this clip. "
            "Describe the posture and movement of the people in these frames: whether someone loses balance, "
            "falls, is lying on the ground, tries to get up, or receives help. "
            'Set event_type to "fall" ONLY if a person is actively falling, collapsing, or lying/collapsed on '
            'the ground in these frames; otherwise set event_type to "normal_scene" and describe the normal '
            "activity briefly.\n"
            'Return JSON: {"event_type": "fall" or "normal_scene", "description": "..."}'
        )
    elif event_type is EventType.NORMAL_SCENE:
        user_prompt = (
            prefix
            + "Describe the scene in these frames: the people present, what they are doing, "
            "and any notable objects or movements. "
            'Set event_type to "fight" if clear physical violence is visible, "fall" if someone falls or is '
            'collapsed on the ground, or "normal_scene" otherwise.\n'
            'Return JSON: {"event_type": "normal_scene" or "fight" or "fall", "description": "..."}'
        )
    else:
        raise ValueError(f"Unsupported event_type: {event_type!r}")

    return FIXED_VISION_SYSTEM_PROMPT, user_prompt


def build_summary_prompts(
    event_type: EventType,
    descriptions: list[str],
    start_s: Optional[float] = None,
    end_s: Optional[float] = None,
    zone_id: Optional[str] = None,
) -> tuple[str, str]:
    """Return (system_prompt, user_prompt) for Pass 2 merged group summarization."""
    if not descriptions:
        raise ValueError("Cannot build a summary prompt for an empty group")

    lines = [f"Event type: {event_type.value}."]
    if zone_id:
        lines.append(f"Camera zone: {zone_id}.")
    if start_s is not None and end_s is not None:
        lines.append(
            f"Time span: {start_s:.1f}s to {end_s:.1f}s ({len(descriptions)} consecutive segments)."
        )
    else:
        lines.append(f"Number of segments: {len(descriptions)}.")
    lines.append("Segment descriptions in chronological order:")
    lines.append("\n".join(f"{n}. {desc}" for n, desc in enumerate(descriptions, start=1)))
    lines.append("Write the merged summary now.")

    return FIXED_SUMMARY_SYSTEM_PROMPT, "\n".join(lines)
