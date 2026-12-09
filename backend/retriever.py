"""Hybrid semantic (NumPy cosine) + keyword (BM25) retrieval with ACL enforcement."""

from collections import Counter
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from api_client import KeyManager, USAGE_MONITOR, call_with_resilience
from config import (
    DB_DIR,
    DEFAULT_MIN_SCORE as CONFIG_MIN_SCORE,
    DEFAULT_TOP_K as CONFIG_TOP_K,
    EMBEDDING_MODEL as CONFIG_EMBEDDING_MODEL,
    ENCRYPTION_AT_REST,
    MASK_PII_BEFORE_EMBEDDING,
)
from crypto import get_or_create_fernet, read_encrypted_json, read_encrypted_npy
from privacy import mask_pii

EMBEDDING_MODEL: str = CONFIG_EMBEDDING_MODEL
DEFAULT_DB_DIR: Path = DB_DIR
DEFAULT_TOP_K: int = CONFIG_TOP_K
DEFAULT_MIN_SCORE: float = CONFIG_MIN_SCORE
NORM_EPSILON: float = 1e-10
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25 keyword matching."""
    return _TOKEN_RE.findall(text.lower())


def is_document_authorized(doc: dict[str, Any], user_id: str | None) -> bool:
    """Enforce document-level access control for user_id."""
    if not user_id:
        return True
    if doc.get("visibility", "private") == "shared":
        return True
    if doc.get("owner_id") == user_id:
        return True
    allowed = doc.get("allowed_users") or []
    return user_id in allowed


def load_index(
    db_dir: Path | str = DEFAULT_DB_DIR,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Load persisted vectors and chunks (encrypted or plain) from db_dir."""
    base_dir = Path(db_dir)
    fernet = get_or_create_fernet(base_dir) if ENCRYPTION_AT_REST else None
    vectors_path = base_dir / "vectors.npy"
    chunks_path = base_dir / "chunks.json"

    vectors = read_encrypted_npy(vectors_path, fernet=fernet)
    chunks_exists = chunks_path.exists() or chunks_path.with_suffix(".json.enc").exists()
    if vectors is None or not chunks_exists:
        raise FileNotFoundError(
            f"Vector index not found in '{base_dir.as_posix()}'. "
            "Upload a document or run index.py first."
        )

    chunks: list[dict[str, Any]] = read_encrypted_json(
        chunks_path, fernet=fernet, default=[]
    )

    if len(vectors) != len(chunks):
        raise ValueError(
            f"Vector count ({len(vectors)}) does not match chunk count ({len(chunks)})."
        )
    if len(vectors) > 0 and vectors.ndim != 2:
        raise ValueError(f"Expected 2D vector matrix, got shape {vectors.shape}.")

    return vectors, chunks


def load_authorized_doc_ids(
    db_dir: Path | str,
    user_id: str | None,
) -> set[str] | None:
    """Return authorized document_ids for user_id, or None when no ACL filtering applies."""
    if not user_id:
        return None
    base_dir = Path(db_dir)
    fernet = get_or_create_fernet(base_dir) if ENCRYPTION_AT_REST else None
    docs_path = base_dir / "documents.json"
    if not docs_path.exists() and not docs_path.with_suffix(".json.enc").exists():
        return None

    docs: list[dict[str, Any]] = read_encrypted_json(
        docs_path, fernet=fernet, default=[]
    )
    return {
        str(doc["document_id"])
        for doc in docs
        if doc.get("document_id") and is_document_authorized(doc, user_id)
    }


def embed_query(
    query: str,
    client: Any | None = None,
    model: str = EMBEDDING_MODEL,
    key_manager: KeyManager | None = None,
) -> np.ndarray:
    """Mask PII in query (if enabled) and embed into a 1D float32 vector."""
    if not query or not query.strip():
        raise ValueError("Query must not be empty.")

    prepared_query = mask_pii(query)[0] if MASK_PII_BEFORE_EMBEDDING else query
    response = call_with_resilience(
        lambda active: active.models.embed_content(model=model, contents=prepared_query),
        client=client,
        key_manager=key_manager,
    )
    USAGE_MONITOR.record_embed([prepared_query])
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
    user_id: str | None = None,
) -> list[dict[str, Any]]:
    """Return deterministically ranked chunks scoring >= min_score, enforcing ACLs and document_ids."""
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")
    if not query or not query.strip():
        return []

    vectors, chunks = load_index(db_dir=db_dir)
    if not chunks:
        return []

    # 1. Enforce retrieval-level access control first
    authorized_ids = load_authorized_doc_ids(db_dir=db_dir, user_id=user_id)
    if authorized_ids is not None:
        if not authorized_ids:
            return []
        keep_acl = [
            i for i, chunk in enumerate(chunks) if chunk.get("document_id") in authorized_ids
        ]
        if not keep_acl:
            return []
        chunks = [chunks[i] for i in keep_acl]
        vectors = vectors[keep_acl]

    # 2. Enforce optional user-checked document_ids filter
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

    key_manager = None if client is not None else KeyManager(env_path=env_path)
    query_vector = embed_query(
        query, client=client, model=model, key_manager=key_manager
    )
    vec_scores = cosine_similarity(vectors, query_vector)
    bm25_raw = compute_bm25_scores(query, [str(c.get("text", "")) for c in chunks])
    bm25_norm = bm25_raw / (bm25_raw + 2.0)

    hybrid_scores = np.clip(0.85 * vec_scores + 0.25 * bm25_norm, -1.0, 1.0)

    # Deterministic ranking: primary = rounded descending score, tie-breaker = ascending chunk_id
    ranked_indices = sorted(
        range(len(chunks)),
        key=lambda idx: (
            -round(float(hybrid_scores[idx]), 6),
            int(chunks[idx].get("chunk_id", idx)),
        ),
    )

    results: list[dict[str, Any]] = []
    for idx in ranked_indices:
        score = float(hybrid_scores[idx])
        if score < min_score:
            break
        results.append(
            {
                **chunks[idx],
                "score": score,
                "vector_score": float(vec_scores[idx]),
                "bm25_score": float(bm25_norm[idx]),
            }
        )
        if len(results) >= top_k:
            break

    return results
