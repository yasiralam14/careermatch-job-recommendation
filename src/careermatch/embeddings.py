from __future__ import annotations

import hashlib
import math

import numpy as np

from .text import tokenize


def _hash_token(token: str, dimension: int) -> tuple[int, float]:
    digest = hashlib.md5(token.encode("utf-8")).digest()
    idx = int.from_bytes(digest[:4], "little") % dimension
    sign = 1.0 if digest[4] % 2 == 0 else -1.0
    return idx, sign


def hashing_embeddings(texts: list[str], dimension: int = 384) -> np.ndarray:
    matrix = np.zeros((len(texts), dimension), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        for token in tokenize(text):
            idx, sign = _hash_token(token, dimension)
            matrix[row_idx, idx] += sign
        norm = float(np.linalg.norm(matrix[row_idx]))
        if norm > 0:
            matrix[row_idx] /= norm
    return matrix


def encode_texts(texts: list[str], backend: str = "hashing", dimension: int = 384, model_name: str = "") -> np.ndarray:
    if backend == "sentence-transformers":
        try:
            from sentence_transformers import SentenceTransformer
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. Install requirements.txt or use embedding.backend=hashing."
            ) from exc
        model = SentenceTransformer(model_name or "sentence-transformers/all-MiniLM-L6-v2")
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
        return np.asarray(vectors, dtype=np.float32)
    return hashing_embeddings(texts, dimension=dimension)


def cosine_top_k(query_vector: np.ndarray, matrix: np.ndarray, k: int) -> list[tuple[int, float]]:
    scores = matrix @ query_vector
    if len(scores) == 0:
        return []
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    ranked = sorted(((int(i), float(scores[i])) for i in idx), key=lambda item: item[1], reverse=True)
    return ranked


def sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)

