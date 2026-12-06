"""Embedding generation and vector store persistence for local notes."""

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from google import genai

from chunker import chunk_notes

EMBEDDING_MODEL: str = "gemini-embedding-001"
DEFAULT_BATCH_SIZE: int = 50
DEFAULT_NOTES_DIR: Path = Path("notes")
DEFAULT_DB_DIR: Path = Path("db")
DEFAULT_ENV_PATH: Path = Path(__file__).resolve().with_name(".env")


def _detect_env_encoding(path: Path) -> str:
    """Detect BOM-based encoding so PowerShell UTF-8/UTF-16 .env files load cleanly."""
    if path.exists():
        prefix = path.read_bytes()[:2]
        if prefix in (b"\xff\xfe", b"\xfe\xff"):
            return "utf-16"
    return "utf-8-sig"


def load_api_key(env_path: Path | None = None) -> str:
    """Load GEMINI_API_KEY from .env/environment and validate it is non-empty."""
    should_override = not os.getenv("GEMINI_API_KEY", "").strip()
    if env_path is not None:
        load_dotenv(
            dotenv_path=env_path,
            override=True,
            encoding=_detect_env_encoding(env_path),
        )
    else:
        if DEFAULT_ENV_PATH.exists():
            load_dotenv(
                dotenv_path=DEFAULT_ENV_PATH,
                override=should_override,
                encoding=_detect_env_encoding(DEFAULT_ENV_PATH),
            )
        load_dotenv(override=False, encoding="utf-8-sig")

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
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
    client: Any,
    model: str = EMBEDDING_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> np.ndarray:
    """Embed a list of texts in batches and return a float32 2D NumPy matrix."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    all_vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        response = client.models.embed_content(model=model, contents=batch)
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
) -> tuple[Path, Path]:
    """Persist the float32 embedding matrix and aligned chunk metadata to disk."""
    if len(vectors) != len(chunks):
        raise ValueError(
            f"Vector count ({len(vectors)}) does not match chunk count ({len(chunks)})."
        )

    target_dir = Path(db_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    vectors_path = target_dir / "vectors.npy"
    chunks_path = target_dir / "chunks.json"

    np.save(vectors_path, np.asarray(vectors, dtype=np.float32))
    chunks_path.write_text(
        json.dumps(chunks, indent=2, ensure_ascii=False),
        encoding="utf-8",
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
    """Chunk notes, embed all chunks in batches, and save db/vectors.npy + db/chunks.json."""
    active_client = (
        client if client is not None else create_genai_client(env_path=env_path)
    )
    chunks = chunk_notes(notes_dir=notes_dir)
    texts = [chunk["text"] for chunk in chunks]
    vectors = embed_texts(
        texts,
        client=active_client,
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
