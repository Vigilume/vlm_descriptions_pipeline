"""Semantic chunk merging using BERTScore F1 and surveillance event_type matching."""
from __future__ import annotations

import math
from typing import Optional

from schemas import ChunkResult

DEFAULT_BERT_THRESHOLD = 0.65


def merge_consecutive_chunks(
    chunks: list[ChunkResult],
    threshold: float = DEFAULT_BERT_THRESHOLD,
    *,
    max_chunks_per_group: Optional[int] = None,
    rescale_with_baseline: bool = False,
) -> list[list[ChunkResult]]:
    """Merge consecutive chunks ONLY if they share event_type AND BERTScore F1 >= threshold.

    Skips BERTScore completely if there are 0 or 1 chunks.
    """
    ordered = sorted(chunks, key=lambda c: c.chunk_index)
    if len(ordered) <= 1:
        return [ordered] if ordered else []

    candidates = [ordered[i].description for i in range(len(ordered) - 1)]
    references = [ordered[i + 1].description for i in range(len(ordered) - 1)]

    # Run on CPU so BERTScore never competes with vLLM's reserved GPU KV cache.
    from bert_score import score as bert_score_fn

    _, _, f1_scores = bert_score_fn(
        candidates,
        references,
        lang="en",
        device="cpu",
        rescale_with_baseline=rescale_with_baseline,
        verbose=False,
    )

    groups: list[list[ChunkResult]] = [[ordered[0]]]
    for i, raw_f1 in enumerate(f1_scores.tolist()):
        f1 = float(raw_f1)
        same_type = ordered[i].event_type == ordered[i + 1].event_type
        within_cap = max_chunks_per_group is None or len(groups[-1]) < max_chunks_per_group
        if same_type and math.isfinite(f1) and f1 >= threshold and within_cap:
            groups[-1].append(ordered[i + 1])
        else:
            groups.append([ordered[i + 1]])

    return groups
