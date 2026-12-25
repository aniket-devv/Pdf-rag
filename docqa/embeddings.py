"""Embedding generation with batching and retry on transient API errors."""

import time
from typing import Callable, Optional, Sequence

import numpy as np
from google.genai import errors, types

from . import config

DOCUMENT_TASK = "RETRIEVAL_DOCUMENT"
QUERY_TASK = "RETRIEVAL_QUERY"

_RETRYABLE_STATUS_CODES = {429, 500, 503}

ProgressCallback = Callable[[int, int], None]


def embed_texts(
    client,
    texts: Sequence[str],
    task_type: str = DOCUMENT_TASK,
    on_progress: Optional[ProgressCallback] = None,
) -> np.ndarray:
    """Embed texts in batches and return an (n, dim) float32 array."""
    total = len(texts)
    vectors: list[list[float]] = []
    for start in range(0, total, config.EMBED_BATCH_SIZE):
        batch = texts[start:start + config.EMBED_BATCH_SIZE]
        vectors.extend(_embed_batch(client, batch, task_type))
        done = start + len(batch)
        if on_progress:
            on_progress(done, total)
        if done < total:
            time.sleep(config.EMBED_BATCH_PAUSE_SECONDS)
    return np.asarray(vectors, dtype=np.float32)


def _embed_batch(client, batch: Sequence[str], task_type: str) -> list[list[float]]:
    for attempt in range(1, config.EMBED_MAX_RETRIES + 1):
        try:
            response = client.models.embed_content(
                model=config.EMBEDDING_MODEL,
                contents=list(batch),
                config=types.EmbedContentConfig(task_type=task_type),
            )
            return [item.values for item in response.embeddings]
        except errors.APIError as exc:
            retryable = getattr(exc, "code", None) in _RETRYABLE_STATUS_CODES
            if not retryable or attempt == config.EMBED_MAX_RETRIES:
                raise
            time.sleep(10 * attempt)
    raise RuntimeError("unreachable")
