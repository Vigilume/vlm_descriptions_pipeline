"""Semantic chunk merging using BERTScore F1 and surveillance event_type matching."""

from bert_score import score as bert_score_fn

from schemas import ChunkDescription

DEFAULT_BERT_THRESHOLD = 0.65


def merge_consecutive_chunks(
    chunks: list[ChunkDescription],
    threshold: float = DEFAULT_BERT_THRESHOLD,
) -> list[list[ChunkDescription]]:
    """Merge consecutive chunks ONLY if they share event_type AND BERTScore F1 >= threshold.

    Skips BERTScore completely if the video has 0 or 1 chunk.
    """
    if len(chunks) <= 1:
        return [chunks] if chunks else []

    candidates = [chunks[i].description for i in range(len(chunks) - 1)]
    references = [chunks[i + 1].description for i in range(len(chunks) - 1)]

    # Run on CPU so BERTScore never competes with vLLM's reserved GPU KV cache.
    _, _, f1_scores = bert_score_fn(candidates, references, lang="en", device="cpu", verbose=False)

    groups: list[list[ChunkDescription]] = [[chunks[0]]]
    for i, f1 in enumerate(f1_scores.tolist()):
        same_type = chunks[i].event_type == chunks[i + 1].event_type
        if same_type and f1 >= threshold:
            groups[-1].append(chunks[i + 1])
        else:
            groups.append([chunks[i + 1]])

    return groups
