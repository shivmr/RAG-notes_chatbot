"""Pure semantic retrieval using NumPy cosine similarity."""

import json
from pathlib import Path
from typing import Any

import numpy as np

from index import create_genai_client

EMBEDDING_MODEL: str = "gemini-embedding-001"
DEFAULT_DB_DIR: Path = Path("db")
DEFAULT_TOP_K: int = 4
DEFAULT_MIN_SCORE: float = 0.45
NORM_EPSILON: float = 1e-10


def load_index(
    db_dir: Path | str = DEFAULT_DB_DIR,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Load persisted vectors.npy and chunks.json from db_dir."""
    base_dir = Path(db_dir)
    vectors_path = base_dir / "vectors.npy"
    chunks_path = base_dir / "chunks.json"

    if not vectors_path.exists() or not chunks_path.exists():
        raise FileNotFoundError(
            f"Vector index not found in '{base_dir.as_posix()}'. "
            "Run index.py first to build vectors.npy and chunks.json."
        )

    vectors = np.load(vectors_path).astype(np.float32, copy=False)
    chunks: list[dict[str, Any]] = json.loads(
        chunks_path.read_text(encoding="utf-8")
    )

    if len(vectors) != len(chunks):
        raise ValueError(
            f"Vector count ({len(vectors)}) does not match chunk count ({len(chunks)})."
        )
    if len(vectors) > 0 and vectors.ndim != 2:
        raise ValueError(f"Expected 2D vector matrix, got shape {vectors.shape}.")

    return vectors, chunks


def embed_query(
    query: str,
    client: Any,
    model: str = EMBEDDING_MODEL,
) -> np.ndarray:
    """Embed a single query string into a 1D float32 vector."""
    if not query or not query.strip():
        raise ValueError("Query must not be empty.")

    response = client.models.embed_content(model=model, contents=query)
    embeddings = getattr(response, "embeddings", None)
    if not embeddings:
        raise RuntimeError(f"No embedding returned from {model} for query.")

    return np.asarray(embeddings[0].values, dtype=np.float32).reshape(-1)


def cosine_similarity(matrix: np.ndarray, query_vector: np.ndarray) -> np.ndarray:
    """Compute exact cosine similarity between a 2D matrix and 1D query vector."""
    matrix_f32 = np.asarray(matrix, dtype=np.float32)
    query_f32 = np.asarray(query_vector, dtype=np.float32).reshape(-1)

    if matrix_f32.shape[0] == 0:
        return np.empty(0, dtype=np.float32)

    if matrix_f32.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {matrix_f32.shape}.")
    if matrix_f32.shape[1] != query_f32.shape[0]:
        raise ValueError(
            f"Dimension mismatch: matrix has {matrix_f32.shape[1]} dims, "
            f"query has {query_f32.shape[0]} dims."
        )

    matrix_norms = np.linalg.norm(matrix_f32, axis=1)
    query_norm = np.linalg.norm(query_f32)
    denominator = matrix_norms * query_norm + NORM_EPSILON
    similarities = (matrix_f32 @ query_f32) / denominator
    return similarities.astype(np.float32, copy=False)


def retrieve(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    min_score: float = DEFAULT_MIN_SCORE,
    db_dir: Path | str = DEFAULT_DB_DIR,
    model: str = EMBEDDING_MODEL,
    client: Any | None = None,
    env_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Return top-k chunk dicts scoring >= min_score sorted by descending similarity."""
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")
    if not query or not query.strip():
        return []

    vectors, chunks = load_index(db_dir=db_dir)
    if not chunks:
        return []

    active_client = (
        client if client is not None else create_genai_client(env_path=env_path)
    )
    query_vector = embed_query(query, client=active_client, model=model)
    scores = cosine_similarity(vectors, query_vector)

    ranked_indices = np.argsort(scores)[::-1]
    results: list[dict[str, Any]] = []
    for idx in ranked_indices:
        score = float(scores[idx])
        if score < min_score:
            break
        results.append({**chunks[int(idx)], "score": score})
        if len(results) >= top_k:
            break

    return results
