"""Plain data structures shared across the pipeline."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    """A piece of document text and the page it came from."""

    page: int
    text: str


@dataclass(frozen=True)
class SearchResult:
    """A retrieved chunk with its cosine similarity to the query."""

    chunk: Chunk
    score: float
