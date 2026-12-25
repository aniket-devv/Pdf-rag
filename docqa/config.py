"""Central configuration for the question-answering pipeline."""

import os

# Models. The generation model can be overridden without touching the code,
# e.g. `set GENERATION_MODEL=gemini-3.5-flash-lite` before starting the app.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
GENERATION_MODEL = os.getenv("GENERATION_MODEL", "gemini-3.5-flash-lite")

# Chunking (characters).
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

# Retrieval.
TOP_K = 4

# Embedding requests are batched and paced to stay within free-tier rate limits.
EMBED_BATCH_SIZE = 20
EMBED_BATCH_PAUSE_SECONDS = 2.0
EMBED_MAX_RETRIES = 5
