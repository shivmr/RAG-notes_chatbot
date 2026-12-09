"""Embedding generation and vector store persistence for local notes."""

import os
from pathlib import Path
from typing import Any

import numpy as np
from google import genai

from api_client import KeyManager, USAGE_MONITOR, call_with_resilience
from chunker import chunk_notes
from config import (
    BATCH_SIZE,
    DB_DIR,
    EMBEDDING_MODEL as CONFIG_EMBEDDING_MODEL,
    ENCRYPTION_AT_REST,
    MASK_PII_BEFORE_EMBEDDING,
    NOTES_DIR,
    load_project_env,
)
from crypto import get_or_create_fernet, write_encrypted_json, write_encrypted_npy
from privacy import mask_pii

EMBEDDING_MODEL: str = CONFIG_EMBEDDING_MODEL
DEFAULT_BATCH_SIZE: int = BATCH_SIZE
DEFAULT_NOTES_DIR: Path = NOTES_DIR
DEFAULT_DB_DIR: Path = DB_DIR


def load_api_key(env_path: Path | None = None) -> str:
    """Load GEMINI_API_KEY from .env/environment and validate it is non-empty."""
    load_project_env(env_path=env_path)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raw_multi = os.getenv("GEMINI_API_KEYS", "").strip()
        if raw_multi:
            api_key = raw_multi.split(",")[0].strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Set GEMINI_API_KEY in .env or your environment."
        )
    return api_key


def create_genai_client(env_path: Path | None = None) -> genai.Client:
    """Create a configured google.genai.Client instance."""
    api_key = load_api_key(env_path=env_path)
    return genai.Client(api_key=api_key)


def embed_texts(
    texts: list[str],
    client: Any | None = None,
    model: str = EMBEDDING_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
    key_manager: KeyManager | None = None,
) -> np.ndarray:
    """Mask PII (if enabled), embed texts in batches with retries, and return float32 2D matrix."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    prepared_texts = (
        [mask_pii(t)[0] for t in texts] if MASK_PII_BEFORE_EMBEDDING else list(texts)
    )

    all_vectors: list[list[float]] = []
    for start in range(0, len(prepared_texts), batch_size):
        batch = prepared_texts[start : start + batch_size]
        response = call_with_resilience(
            lambda active: active.models.embed_content(model=model, contents=batch),
            client=client,
            key_manager=key_manager,
        )
        USAGE_MONITOR.record_embed(batch)
        embeddings = getattr(response, "embeddings", None)
        if embeddings is None or len(embeddings) != len(batch):
            received = 0 if embeddings is None else len(embeddings)
            raise RuntimeError(
                f"Expected {len(batch)} embeddings from {model}, got {received}."
            )
        all_vectors.extend(list(item.values) for item in embeddings)

    vectors = np.asarray(all_vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(texts):
        raise RuntimeError(
            f"Unexpected embedding matrix shape {vectors.shape} for {len(texts)} texts."
        )
    return vectors


def save_index(
    vectors: np.ndarray,
    chunks: list[dict[str, Any]],
    db_dir: Path | str = DEFAULT_DB_DIR,
    encrypt: bool = ENCRYPTION_AT_REST,
) -> tuple[Path, Path]:
    """Persist the float32 embedding matrix and aligned chunk metadata to disk."""
    if len(vectors) != len(chunks):
        raise ValueError(
            f"Vector count ({len(vectors)}) does not match chunk count ({len(chunks)})."
        )

    target_dir = Path(db_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    fernet = get_or_create_fernet(target_dir) if encrypt else None

    vectors_path = target_dir / "vectors.npy"
    chunks_path = target_dir / "chunks.json"

    write_encrypted_npy(
        vectors_path,
        np.asarray(vectors, dtype=np.float32),
        fernet=fernet,
        enabled=encrypt,
    )
    write_encrypted_json(
        chunks_path,
        chunks,
        fernet=fernet,
        enabled=encrypt,
    )
    return vectors_path, chunks_path


def build_index(
    notes_dir: Path | str = DEFAULT_NOTES_DIR,
    db_dir: Path | str = DEFAULT_DB_DIR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    model: str = EMBEDDING_MODEL,
    client: Any | None = None,
    env_path: Path | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Chunk notes, mask PII before embedding, embed in batches, and save index."""
    if client is None:
        load_api_key(env_path=env_path)
    chunks = chunk_notes(notes_dir=notes_dir)
    if MASK_PII_BEFORE_EMBEDDING:
        for chunk in chunks:
            chunk["text"], _ = mask_pii(chunk["text"])
    texts = [chunk["text"] for chunk in chunks]
    vectors = embed_texts(
        texts,
        client=client,
        model=model,
        batch_size=batch_size,
    )
    save_index(vectors, chunks, db_dir=db_dir)
    return vectors, chunks


def main() -> None:
    """CLI entry point to build the local vector index."""
    vectors, chunks = build_index()
    print(
        f"Indexed {len(chunks)} chunks into "
        f"{(DEFAULT_DB_DIR / 'vectors.npy').as_posix()} {vectors.shape} and "
        f"{(DEFAULT_DB_DIR / 'chunks.json').as_posix()}."
    )


if __name__ == "__main__":
    main()
