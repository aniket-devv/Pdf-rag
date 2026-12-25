"""PDF text extraction and chunking."""

from pypdf import PdfReader

from . import config
from .models import Chunk


def extract_pages(pdf_file) -> list[tuple[int, str]]:
    """Return (page_number, text) for every page of the PDF."""
    reader = PdfReader(pdf_file)
    return [(i, page.extract_text() or "") for i, page in enumerate(reader.pages, start=1)]


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into overlapping pieces, preferring to break at whitespace."""
    text = " ".join(text.split())
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + size // 2, end)
            if boundary != -1:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return pieces


def chunk_pages(
    pages: list[tuple[int, str]],
    size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
) -> list[Chunk]:
    """Chunk each page separately so every chunk keeps its page number."""
    return [
        Chunk(page=page_number, text=piece)
        for page_number, text in pages
        for piece in split_text(text, size, overlap)
    ]
