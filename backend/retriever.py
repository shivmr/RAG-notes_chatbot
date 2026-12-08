"""Hybrid semantic (NumPy cosine) + keyword (BM25) retrieval."""

from collections import Counter
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from config import (
    DB_DIR,
    DEFAULT_MIN_SCORE as CONFIG_MIN_SCORE,
    DEFAULT_TOP_K as CONFIG_TOP_K,
    EMBEDDING_MODEL as CONFIG_EMBEDDING_MODEL,
)
from index import create_genai_client

EMBEDDING_MODEL: str = CONFIG_EMBEDDING_MODEL
DEFAULT_DB_DIR: Path = DB_DIR
DEFAULT_TOP_K: int = CONFIG_TOP_K
DEFAULT_MIN_SCORE: float = CONFIG_MIN_SCORE
NORM_EPSILON: float = 1e-10
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25 keyword matching."""
    return _TOKEN_RE.findall(text.lower())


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
            "Upload a document or run index.py first."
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


def compute_bm25_scores(
    query: str,
    texts: list[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> np.ndarray:
    """Compute Okapi BM25 scores for query across texts."""
    num_docs = len(texts)
    if num_docs == 0:
        return np.empty(0, dtype=np.float32)

    query_terms = tokenize(query)
    if not query_terms:
        return np.zeros(num_docs, dtype=np.float32)

    tokenized_docs = [tokenize(t) for t in texts]
    doc_lengths = [len(tokens) for tokens in tokenized_docs]
    avg_dl = sum(doc_lengths) / num_docs if num_docs else 1.0
    if avg_dl <= 0:
        return np.zeros(num_docs, dtype=np.float32)

    term_freqs = [Counter(tokens) for tokens in tokenized_docs]
    unique_query_terms = set(query_terms)

    doc_freqs: dict[str, int] = {
        term: sum(1 for tf in term_freqs if tf[term] > 0)
        for term in unique_query_terms
    }

    scores = np.zeros(num_docs, dtype=np.float32)
    for term in unique_query_terms:
        df = doc_freqs[term]
        if df == 0:
            continue
        idf = math.log((num_docs - df + 0.5) / (df + 0.5) + 1.0)
        for idx, tf_map in enumerate(term_freqs):
            freq = tf_map[term]
            if freq == 0:
                continue
            dl = doc_lengths[idx]
            denom = freq + k1 * (1.0 - b + b * (dl / avg_dl))
            scores[idx] += float(idf * ((freq * (k1 + 1.0)) / denom))

    return scores


def retrieve(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    min_score: float = DEFAULT_MIN_SCORE,
    db_dir: Path | str = DEFAULT_DB_DIR,
    model: str = EMBEDDING_MODEL,
    client: Any | None = None,
    env_path: Path | None = None,
    document_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return top-k hybrid-ranked chunks scoring >= min_score, optionally scoped to document_ids."""
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")
    if not query or not query.strip():
        return []

    vectors, chunks = load_index(db_dir=db_dir)
    if not chunks:
        return []

    if document_ids is not None:
        allowed = set(document_ids)
        if not allowed:
            return []
        keep_indices = [
            i for i, chunk in enumerate(chunks) if chunk.get("document_id") in allowed
        ]
        if not keep_indices:
            return []
        chunks = [chunks[i] for i in keep_indices]
        vectors = vectors[keep_indices]

    active_client = (
        client if client is not None else create_genai_client(env_path=env_path)
    )
    query_vector = embed_query(query, client=active_client, model=model)
    vec_scores = cosine_similarity(vectors, query_vector)
    bm25_raw = compute_bm25_scores(query, [str(c.get("text", "")) for c in chunks])
    bm25_norm = bm25_raw / (bm25_raw + 2.0)

    hybrid_scores = np.clip(0.85 * vec_scores + 0.25 * bm25_norm, -1.0, 1.0)
    ranked_indices = np.argsort(hybrid_scores)[::-1]

    results: list[dict[str, Any]] = []
    for idx in ranked_indices:
        score = float(hybrid_scores[idx])
        if score < min_score:
            break
        results.append(
            {
                **chunks[int(idx)],
                "score": score,
                "vector_score": float(vec_scores[int(idx)]),
                "bm25_score": float(bm25_norm[int(idx)]),
            }
        )
        if len(results) >= top_k:
            break

    return results
