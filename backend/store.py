"""Persistent document manifest, deduplication, and incremental vector store."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import threading
from typing import Any

import numpy as np

from chunker import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    _format_source,
    chunk_file,
    discover_note_files,
)
from config import BATCH_SIZE, DB_DIR, EMBEDDING_MODEL, NOTES_DIR
from index import create_genai_client, embed_texts, save_index


def compute_sha256(data: bytes) -> str:
    """Compute hex SHA-256 checksum for deduplication."""
    return hashlib.sha256(data).hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class DocumentStore:
    """Thread-safe disk-backed store for documents, chunks, and float32 vectors."""

    def __init__(
        self,
        notes_dir: Path | str = NOTES_DIR,
        db_dir: Path | str = DB_DIR,
        client: Any | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        self.notes_dir = Path(notes_dir)
        self.db_dir = Path(db_dir)
        self.client = client
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._lock = threading.RLock()
        self._documents: list[dict[str, Any]] = []
        self._chunks: list[dict[str, Any]] = []
        self._vectors: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.load()

    @property
    def documents_path(self) -> Path:
        return self.db_dir / "documents.json"

    def load(self) -> None:
        """Load persisted documents.json, chunks.json, and vectors.npy from disk."""
        with self._lock:
            self.db_dir.mkdir(parents=True, exist_ok=True)
            vectors_path = self.db_dir / "vectors.npy"
            chunks_path = self.db_dir / "chunks.json"

            if self.documents_path.exists():
                self._documents = json.loads(
                    self.documents_path.read_text(encoding="utf-8")
                )
            else:
                self._documents = []

            if vectors_path.exists() and chunks_path.exists():
                loaded_vectors = np.load(vectors_path).astype(np.float32, copy=False)
                loaded_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
                if len(loaded_vectors) == len(loaded_chunks):
                    self._vectors = loaded_vectors
                    self._chunks = loaded_chunks
                else:
                    self._vectors = np.empty((0, 0), dtype=np.float32)
                    self._chunks = []
            else:
                self._vectors = np.empty((0, 0), dtype=np.float32)
                self._chunks = []

    def _persist_locked(self) -> None:
        """Persist documents, chunks, and vectors to disk while holding self._lock."""
        self.db_dir.mkdir(parents=True, exist_ok=True)
        for idx, chunk in enumerate(self._chunks):
            chunk["chunk_id"] = idx
        save_index(self._vectors, self._chunks, db_dir=self.db_dir)
        self.documents_path.write_text(
            json.dumps(self._documents, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _get_client(self) -> Any:
        return self.client if self.client is not None else create_genai_client()

    def list_documents(self) -> list[dict[str, Any]]:
        """Return copies of all persisted document records."""
        with self._lock:
            return [dict(doc) for doc in self._documents]

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        """Return a copy of a single document record by ID."""
        with self._lock:
            for doc in self._documents:
                if doc["document_id"] == document_id:
                    return dict(doc)
        return None

    def get_stats(self) -> dict[str, int]:
        """Return counts of ready documents and indexed chunks."""
        with self._lock:
            ready_docs = sum(
                1 for doc in self._documents if doc.get("status") == "ready"
            )
            return {
                "documents": len(self._documents),
                "ready_documents": ready_docs,
                "chunks": len(self._chunks),
            }

    def _remove_document_data_locked(self, doc_id: str, source: str | None = None) -> None:
        """Remove a document record and its aligned chunks/vectors while locked."""
        self._documents = [
            doc for doc in self._documents if doc["document_id"] != doc_id
        ]
        keep_indices = [
            idx
            for idx, chunk in enumerate(self._chunks)
            if chunk.get("document_id") != doc_id
            and (source is None or chunk.get("source") != source)
        ]
        if len(keep_indices) != len(self._chunks):
            self._chunks = [self._chunks[i] for i in keep_indices]
            if keep_indices and self._vectors.ndim == 2:
                self._vectors = self._vectors[keep_indices]
            else:
                self._vectors = np.empty((0, 0), dtype=np.float32)

    def _update_document_locked(self, doc_id: str, **updates: Any) -> None:
        for doc in self._documents:
            if doc["document_id"] == doc_id:
                doc.update(updates)
                break

    def prepare_upload(
        self, filename: str, file_bytes: bytes
    ) -> tuple[dict[str, Any], dict[str, Any], Path | None]:
        """
        Save uploaded bytes unless duplicate SHA-256 already exists.

        Returns (document_record, duplicate_info, saved_path_or_None).
        """
        sha256 = compute_sha256(file_bytes)
        safe_name = Path(filename).name
        target_path = self.notes_dir / safe_name

        with self._lock:
            # 1. Exact duplicate by SHA-256 checksum
            for existing in self._documents:
                if existing.get("sha256") == sha256 and existing.get("status") == "ready":
                    info = {
                        "duplicate": True,
                        "duplicate_reason": "identical_content",
                        "message": (
                            f'"{safe_name}" has identical content to already indexed '
                            f'"{existing["filename"]}" (skipped re-embedding).'
                        ),
                    }
                    return dict(existing), info, None

            # 2. Same filename with different content -> replace previous entry
            replaced = False
            for existing in list(self._documents):
                if existing["filename"].lower() == safe_name.lower():
                    self._remove_document_data_locked(
                        existing["document_id"], existing.get("source")
                    )
                    replaced = True

            self.notes_dir.mkdir(parents=True, exist_ok=True)
            target_path.write_bytes(file_bytes)
            source = _format_source(target_path)
            doc_id = f"doc_{sha256[:12]}"
            record: dict[str, Any] = {
                "document_id": doc_id,
                "filename": safe_name,
                "source": source,
                "sha256": sha256,
                "size_bytes": len(file_bytes),
                "status": "chunking",
                "chunk_count": None,
                "error": None,
                "uploaded_at": _utc_now_iso(),
            }
            self._documents.insert(0, record)
            self._persist_locked()

            info = {
                "duplicate": replaced,
                "duplicate_reason": "replaced_same_name" if replaced else None,
                "message": (
                    f'Replaced existing "{safe_name}" with updated content.'
                    if replaced
                    else None
                ),
            }
            return dict(record), info, target_path

    def index_document(self, doc_id: str, file_path: Path) -> None:
        """Chunk and embed a single document, updating status stages on disk."""
        try:
            with self._lock:
                self._update_document_locked(doc_id, status="chunking", error=None)
                self._persist_locked()

            new_chunks = chunk_file(
                file_path,
                document_id=doc_id,
                chunk_size=self.chunk_size,
                overlap=self.chunk_overlap,
            )
            if not new_chunks:
                with self._lock:
                    self._update_document_locked(
                        doc_id,
                        status="failed",
                        chunk_count=0,
                        error=(
                            f"No selectable text found in '{file_path.name}' "
                            "(it may be empty or a scanned/image-only PDF)."
                        ),
                    )
                    self._persist_locked()
                return

            with self._lock:
                self._update_document_locked(doc_id, status="embedding")
                self._persist_locked()

            active_client = self._get_client()
            texts = [chunk["text"] for chunk in new_chunks]
            new_vectors = embed_texts(
                texts,
                client=active_client,
                model=EMBEDDING_MODEL,
                batch_size=BATCH_SIZE,
            )

            with self._lock:
                if self.get_document(doc_id) is None:
                    return
                if self._vectors.size == 0 or self._vectors.ndim != 2:
                    self._vectors = new_vectors
                else:
                    self._vectors = np.vstack([self._vectors, new_vectors]).astype(
                        np.float32, copy=False
                    )
                self._chunks.extend(new_chunks)
                self._update_document_locked(
                    doc_id,
                    status="ready",
                    chunk_count=len(new_chunks),
                    error=None,
                )
                self._persist_locked()
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._update_document_locked(
                    doc_id,
                    status="failed",
                    error=str(exc) or "Failed to index document.",
                )
                self._persist_locked()

    def index_document_async(self, doc_id: str, file_path: Path) -> None:
        """Run index_document in a background daemon thread."""
        thread = threading.Thread(
            target=self.index_document,
            args=(doc_id, file_path),
            daemon=True,
        )
        thread.start()

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document and its vectors/chunks/source file."""
        with self._lock:
            target = self.get_document(doc_id)
            if target is None:
                return False

            source = target.get("source")
            filename = target.get("filename")
            self._remove_document_data_locked(doc_id, source)
            self._persist_locked()

            if filename:
                candidate = self.notes_dir / Path(filename).name
                if candidate.exists() and candidate.is_file():
                    still_referenced = any(
                        d.get("filename") == filename for d in self._documents
                    )
                    if not still_referenced:
                        candidate.unlink()
            return True

    def clear_all(self) -> None:
        """Remove all indexed documents, chunks, vectors, and note files."""
        with self._lock:
            for file_path in discover_note_files(self.notes_dir):
                file_path.unlink(missing_ok=True)
            self._documents = []
            self._chunks = []
            self._vectors = np.empty((0, 0), dtype=np.float32)
            self._persist_locked()

    def sync_notes_dir(self) -> None:
        """Adopt pre-indexed chunks or index untracked files in notes_dir."""
        files = discover_note_files(self.notes_dir)
        pending: list[tuple[str, Path]] = []

        with self._lock:
            changed = False
            for file_path in files:
                file_bytes = file_path.read_bytes()
                sha256 = compute_sha256(file_bytes)
                source = _format_source(file_path)
                existing_by_hash = next(
                    (d for d in self._documents if d.get("sha256") == sha256),
                    None,
                )
                if existing_by_hash is not None:
                    if existing_by_hash.get("status") in {"chunking", "embedding"}:
                        pending.append((existing_by_hash["document_id"], file_path))
                    continue

                doc_id = f"doc_{sha256[:12]}"
                matching_chunks = [
                    c for c in self._chunks if c.get("source") == source
                ]
                if matching_chunks:
                    for idx, chunk in enumerate(matching_chunks):
                        chunk["document_id"] = doc_id
                        chunk.setdefault("chunk_index", idx)
                    self._documents.append(
                        {
                            "document_id": doc_id,
                            "filename": file_path.name,
                            "source": source,
                            "sha256": sha256,
                            "size_bytes": len(file_bytes),
                            "status": "ready",
                            "chunk_count": len(matching_chunks),
                            "error": None,
                            "uploaded_at": _utc_now_iso(),
                        }
                    )
                    changed = True
                else:
                    self._documents.append(
                        {
                            "document_id": doc_id,
                            "filename": file_path.name,
                            "source": source,
                            "sha256": sha256,
                            "size_bytes": len(file_bytes),
                            "status": "chunking",
                            "chunk_count": None,
                            "error": None,
                            "uploaded_at": _utc_now_iso(),
                        }
                    )
                    pending.append((doc_id, file_path))
                    changed = True

            if changed:
                self._persist_locked()

        for doc_id, file_path in pending:
            self.index_document(doc_id, file_path)

    def sync_notes_dir_async(self) -> None:
        """Run sync_notes_dir in a background thread at startup."""
        thread = threading.Thread(target=self.sync_notes_dir, daemon=True)
        thread.start()
