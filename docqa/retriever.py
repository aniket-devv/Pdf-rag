"""In-memory vector index using cosine similarity."""

import numpy as np


class VectorIndex:
    """Stores L2-normalised vectors so a dot product equals cosine similarity."""

    def __init__(self, vectors: np.ndarray):
        self._matrix = self._normalise(np.asarray(vectors, dtype=np.float32))

    @staticmethod
    def _normalise(matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms

    def __len__(self) -> int:
        return len(self._matrix)

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[int, float]]:
        """Return (row_index, similarity) for the k closest rows, best first."""
        query = self._normalise(np.asarray(query_vector, dtype=np.float32))
        scores = self._matrix @ query
        top = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i])) for i in top]
