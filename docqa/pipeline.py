"""High-level entry points used by the application."""

from dataclasses import dataclass
from typing import Optional

from google import genai

from . import config
from .embeddings import DOCUMENT_TASK, QUERY_TASK, ProgressCallback, embed_texts
from .generator import generate_answer
from .loader import chunk_pages, extract_pages
from .models import Chunk, SearchResult
from .retriever import VectorIndex


@dataclass
class KnowledgeBase:
    """A processed document: its chunks and the vector index over them."""

    name: str
    page_count: int
    chunks: list[Chunk]
    index: VectorIndex


def create_client(api_key: str):
    return genai.Client(api_key=api_key)


def build_knowledge_base(
    client,
    pdf_file,
    name: str,
    on_progress: Optional[ProgressCallback] = None,
) -> KnowledgeBase:
    pages = extract_pages(pdf_file)
    chunks = chunk_pages(pages)
    if not chunks:
        raise ValueError(
            "No text could be extracted from this PDF. "
            "It may be a scanned document made of images."
        )
    vectors = embed_texts(client, [c.text for c in chunks], DOCUMENT_TASK, on_progress)
    return KnowledgeBase(name=name, page_count=len(pages), chunks=chunks, index=VectorIndex(vectors))


def retrieve(client, kb: KnowledgeBase, question: str, k: int = config.TOP_K) -> list[SearchResult]:
    query_vector = embed_texts(client, [question], QUERY_TASK)[0]
    return [
        SearchResult(chunk=kb.chunks[i], score=score)
        for i, score in kb.index.search(query_vector, k)
    ]


def ask(client, kb: KnowledgeBase, question: str) -> tuple[str, list[SearchResult]]:
    results = retrieve(client, kb, question)
    return generate_answer(client, question, results), results
