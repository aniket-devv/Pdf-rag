"""Answer generation grounded in retrieved excerpts."""

from typing import Sequence

from . import config
from .models import SearchResult

PROMPT_TEMPLATE = """You answer questions about a PDF document using only the excerpts below.

Rules:
- Base the answer strictly on the excerpts. Do not use outside knowledge.
- Cite the supporting page numbers in the form (Page N).
- If the excerpts do not contain the answer, say that the document does not appear to cover it.
- Reply in the same language as the question.

Excerpts:
{context}

Question: {question}

Answer:"""


def generate_answer(client, question: str, results: Sequence[SearchResult]) -> str:
    context = "\n\n".join(f"[Page {r.chunk.page}]\n{r.chunk.text}" for r in results)
    response = client.models.generate_content(
        model=config.GENERATION_MODEL,
        contents=PROMPT_TEMPLATE.format(context=context, question=question),
    )
    text = (response.text or "").strip()
    return text or "The model returned an empty response. Please try rephrasing the question."
