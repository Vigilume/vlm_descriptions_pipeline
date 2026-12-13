"""Prompt templates for CCTV surveillance captioning and event summarization."""

CAPTION_PROMPT = """You are a CCTV surveillance analyst reviewing a video clip ({start_sec:.2f}s to {end_sec:.2f}s).
Describe the scene and people's actions as one continuous, objective paragraph (do not describe frames individually like "frame 1...").
Classify `event_type` as "fight" ONLY if there is clear physical violence (punching, kicking, hitting, grappling, pushing, brawling, physical altercation or pinning/restraining another person by lying or sitting on top of them and using body weight to hold them down or prevent them from moving or getting up.
); otherwise "normal".

Return ONLY valid JSON with no extra text:
{{
  "start_sec": {start_sec},
  "end_sec": {end_sec},
  "event_type": "fight" or "normal",
  "description": "Continuous objective description of the clip.",
  "reasoning": "Brief visual evidence for fight or normal."
}}"""

SUMMARIZE_PROMPT = """Merge these consecutive CCTV segment descriptions (all "{event_type}", {start_sec:.2f}s to {end_sec:.2f}s) into ONE concise, objective paragraph.
Remove duplicates, avoid phrases like "At 3.0s" or "In the first segment", and stick strictly to the facts:

{segments}"""
