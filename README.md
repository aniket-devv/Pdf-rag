# PDF Assistant

A retrieval-augmented generation (RAG) application for asking questions about PDF documents. Answers are grounded in the uploaded document and include page references, with the supporting passages available for verification.

## Features

- Question answering over any text-based PDF, in English or Hindi
- Page citations in every answer, such as "(Page 12)"
- Expandable source panel showing the exact passages used
- Graceful handling of questions the document does not cover
- Streamlit interface with a conversation history

## Architecture

```mermaid
flowchart LR
    A[PDF] --> B[Text extraction]
    B --> C[Chunking]
    C --> D[Embeddings]
    D --> E[(Vector index)]
    Q[Question] --> F[Query embedding]
    F --> G[Similarity search]
    E --> G
    G --> H[Gemini]
    H --> I[Answer with page references]
```

1. Text is extracted page by page with `pypdf`.
2. Each page is split into overlapping chunks of about 800 characters, breaking at word boundaries.
3. Chunks are embedded with `gemini-embedding-001` and stored in an in-memory index.
4. A question is embedded the same way, and the four most similar chunks are found by cosine similarity.
5. Those chunks and the question are sent to Gemini, which answers using only the supplied excerpts.

## Tech stack

| Component | Technology |
|---|---|
| Language | Python 3.10 - 3.13 |
| PDF parsing | pypdf |
| Embeddings | Gemini `gemini-embedding-001` |
| Vector search | NumPy (cosine similarity) |
| Generation | Gemini `gemini-3.5-flash-lite` |
| Interface | Streamlit |

## Project structure

```
pdf-rag/
├── app.py                 # Streamlit interface
├── docqa/
│   ├── config.py          # Models and tuning parameters
│   ├── models.py          # Chunk and SearchResult data classes
│   ├── loader.py          # PDF extraction and chunking
│   ├── embeddings.py      # Batched embedding calls with retries
│   ├── retriever.py       # Vector index and similarity search
│   ├── generator.py       # Prompt construction and answer generation
│   └── pipeline.py        # build_knowledge_base, retrieve, ask
├── .streamlit/config.toml # Theme
└── requirements.txt
```

## Getting started

```bash
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Create a free API key in [Google AI Studio](https://aistudio.google.com) and either enter it in the sidebar or set it as an environment variable:

```bash
set GEMINI_API_KEY=your-key    # macOS/Linux: export GEMINI_API_KEY=your-key
```

## Configuration

Defaults are defined in `docqa/config.py`.

| Setting | Default | Description |
|---|---|---|
| `GENERATION_MODEL` | `gemini-3.5-flash-lite` | Model used to write answers (environment variable override supported) |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Model used for embeddings (environment variable override supported) |
| `CHUNK_SIZE` | 800 | Maximum characters per chunk |
| `CHUNK_OVERLAP` | 100 | Characters shared between consecutive chunks |
| `TOP_K` | 4 | Number of chunks retrieved per question |

## Deployment

The app can be hosted on [Streamlit Community Cloud](https://share.streamlit.io). Push the repository to GitHub, create a new app with `app.py` as the entry point, and add the key under **Advanced settings → Secrets**:

```toml
GEMINI_API_KEY = "your-key"
```

## Limitations

- Scanned PDFs without a text layer are not supported; OCR is not included.
- The index is held in memory and rebuilt each time a document is processed.
- Tables and multi-column layouts may extract imperfectly.
