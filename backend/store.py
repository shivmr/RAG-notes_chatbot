"""Encrypted, ACL-enforced, queued document store, chat history, and retention manager."""

from datetime import datetime, timedelta, timezone
import hashlib
from pathlib import Path
import queue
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
from config import (
    AUTO_SUMMARIZE_ON_UPLOAD,
    BATCH_SIZE,
    DB_DIR,
    DEFAULT_USER_ID,
    EMBEDDING_MODEL,
    ENCRYPTION_AT_REST,
    MASK_PII_BEFORE_EMBEDDING,
    MAX_CHUNKS_PER_DOC,
    MAX_DOCUMENTS,
    NOTES_DIR,
    RETENTION_DAYS,
)
from crypto import (
    get_or_create_fernet,
    read_encrypted_json,
    read_encrypted_npy,
    write_encrypted_json,
)
from index import create_genai_client, embed_texts, save_index
from privacy import mask_pii
from retriever import is_document_authorized
from study import summarize_chunks


def compute_sha256(data: bytes) -> str:
    """Compute hex SHA-256 checksum for deduplication."""
    return hashlib.sha256(data).hexdigest()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _to_iso(dt: datetime) -> str:
    return dt.isoformat().replace("+00:00", "Z")


def _parse_iso(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None


class DocumentStore:
    """Thread-safe encrypted store with upload queue, ACLs, chat history, and retention."""

    def __init__(
        self,
        notes_dir: Path | str = NOTES_DIR,
        db_dir: Path | str = DB_DIR,
        client: Any | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        encrypt: bool = ENCRYPTION_AT_REST,
        auto_summarize: bool = AUTO_SUMMARIZE_ON_UPLOAD,
        retention_days: int = RETENTION_DAYS,
        start_worker: bool = True,
    ) -> None:
        self.notes_dir = Path(notes_dir)
        self.db_dir = Path(db_dir)
        self.client = client
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encrypt = encrypt
        self.auto_summarize = auto_summarize
        self.retention_days = retention_days

        self._lock = threading.RLock()
        self._fernet = get_or_create_fernet(self.db_dir) if self.encrypt else None
        self._documents: list[dict[str, Any]] = []
        self._chunks: list[dict[str, Any]] = []
        self._vectors: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._chats: dict[str, list[dict[str, Any]]] = {}

        self._queue: queue.Queue[tuple[str, Path]] = queue.Queue()
        self._worker_started = False
        self.load()
        self.purge_expired_documents()
        if start_worker:
            self._ensure_worker()

    @property
    def documents_path(self) -> Path:
        return self.db_dir / "documents.json"

    @property
    def chats_path(self) -> Path:
        return self.db_dir / "chats.json"

    def _ensure_worker(self) -> None:
        with self._lock:
            if self._worker_started:
                return
            self._worker_started = True
            worker = threading.Thread(
                target=self._queue_worker,
                name="rag-ingestion-worker",
                daemon=True,
            )
            worker.start()

    def _queue_worker(self) -> None:
        while True:
            doc_id, file_path = self._queue.get()
            try:
                self.index_document(doc_id, file_path)
            finally:
                self._queue.task_done()

    def load(self) -> None:
        """Load persisted documents, chunks, vectors, and chat history from disk."""
        with self._lock:
            self.db_dir.mkdir(parents=True, exist_ok=True)
            self._documents = read_encrypted_json(
                self.documents_path, fernet=self._fernet, default=[]
            )
            self._chats = read_encrypted_json(
                self.chats_path, fernet=self._fernet, default={}
            )

            vectors_path = self.db_dir / "vectors.npy"
            chunks_path = self.db_dir / "chunks.json"
            loaded_vectors = read_encrypted_npy(vectors_path, fernet=self._fernet)
            loaded_chunks = read_encrypted_json(
                chunks_path, fernet=self._fernet, default=[]
            )

            if loaded_vectors is not None and len(loaded_vectors) == len(loaded_chunks):
                self._vectors = loaded_vectors
                self._chunks = loaded_chunks
            else:
                self._vectors = np.empty((0, 0), dtype=np.float32)
                self._chunks = []

            migrated = False
            for doc in self._documents:
                if "owner_id" not in doc:
                    doc["owner_id"] = DEFAULT_USER_ID
                    migrated = True
                if "visibility" not in doc:
                    doc["visibility"] = "shared"
                    migrated = True
                if "allowed_users" not in doc:
                    doc["allowed_users"] = [doc["owner_id"]]
                    migrated = True

            if migrated or (
                self.encrypt
                and (
                    self.documents_path.exists()
                    or chunks_path.exists()
                    or vectors_path.exists()
                )
            ):
                self._persist_locked()

    def _persist_locked(self) -> None:
        """Persist documents, chunks, vectors, and chats to disk while locked."""
        self.db_dir.mkdir(parents=True, exist_ok=True)
        for idx, chunk in enumerate(self._chunks):
            chunk["chunk_id"] = idx
        save_index(
            self._vectors,
            self._chunks,
            db_dir=self.db_dir,
            encrypt=self.encrypt,
        )
        write_encrypted_json(
            self.documents_path,
            self._documents,
            fernet=self._fernet,
            enabled=self.encrypt,
        )
        write_encrypted_json(
            self.chats_path,
            self._chats,
            fernet=self._fernet,
            enabled=self.encrypt,
        )

    def _get_client(self) -> Any:
        return self.client if self.client is not None else create_genai_client()

    # --- Document Queries & ACLs ---

    def list_documents(self, user_id: str | None = None) -> list[dict[str, Any]]:
        """Return copies of persisted document records authorized for user_id."""
        with self._lock:
            return [
                dict(doc)
                for doc in self._documents
                if is_document_authorized(doc, user_id)
            ]

    def get_document(
        self, document_id: str, user_id: str | None = None
    ) -> dict[str, Any] | None:
        """Return a copy of a document record if it exists and user_id is authorized."""
        with self._lock:
            for doc in self._documents:
                if doc["document_id"] == document_id:
                    if not is_document_authorized(doc, user_id):
                        return None
                    return dict(doc)
        return None

    def get_chunks_for_documents(
        self,
        document_ids: list[str] | None = None,
        user_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return non-summary chunks filtered by ACLs and optional document_ids."""
        with self._lock:
            authorized_ids = {
                doc["document_id"]
                for doc in self._documents
                if doc.get("status") == "ready" and is_document_authorized(doc, user_id)
            }
            if document_ids is not None:
                authorized_ids &= set(document_ids)
            return [
                dict(chunk)
                for chunk in self._chunks
                if chunk.get("document_id") in authorized_ids
            ]

    def get_stats(self, user_id: str | None = None) -> dict[str, int]:
        """Return counts of documents, ready documents, chunks, and queue depth."""
        with self._lock:
            visible_docs = [
                doc for doc in self._documents if is_document_authorized(doc, user_id)
            ]
            visible_ids = {doc["document_id"] for doc in visible_docs}
            ready_docs = sum(1 for doc in visible_docs if doc.get("status") == "ready")
            visible_chunks = (
                len(self._chunks)
                if not user_id
                else sum(
                    1 for c in self._chunks if c.get("document_id") in visible_ids
                )
            )
            return {
                "documents": len(visible_docs),
                "ready_documents": ready_docs,
                "chunks": visible_chunks,
                "queue_size": self._queue.qsize(),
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

    # --- Upload, Deduplication, Queueing, and Indexing ---

    def prepare_upload(
        self,
        filename: str,
        file_bytes: bytes,
        owner_id: str = DEFAULT_USER_ID,
        visibility: str = "private",
    ) -> tuple[dict[str, Any], dict[str, Any], Path | None]:
        """
        Save uploaded bytes unless duplicate SHA-256 exists for an authorized doc.

        Enforces MAX_DOCUMENTS limit and deduplication.
        """
        sha256 = compute_sha256(file_bytes)
        safe_name = Path(filename).name
        target_path = self.notes_dir / safe_name

        with self._lock:
            for existing in self._documents:
                if (
                    existing.get("sha256") == sha256
                    and existing.get("status") == "ready"
                    and is_document_authorized(existing, owner_id)
                ):
                    info = {
                        "duplicate": True,
                        "duplicate_reason": "identical_content",
                        "message": (
                            f'"{safe_name}" has identical content to already indexed '
                            f'"{existing["filename"]}" (skipped re-embedding).'
                        ),
                    }
                    return dict(existing), info, None

            replaced = False
            for existing in list(self._documents):
                if (
                    existing["filename"].lower() == safe_name.lower()
                    and existing.get("owner_id", DEFAULT_USER_ID) == owner_id
                ):
                    self._remove_document_data_locked(
                        existing["document_id"], existing.get("source")
                    )
                    replaced = True

            if len(self._documents) >= MAX_DOCUMENTS:
                raise ValueError(
                    f"Document limit reached ({MAX_DOCUMENTS} documents). "
                    "Remove an old document before uploading more."
                )

            self.notes_dir.mkdir(parents=True, exist_ok=True)
            target_path.write_bytes(file_bytes)
            source = _format_source(target_path)
            now = _utc_now()
            expires_at = (
                _to_iso(now + timedelta(days=self.retention_days))
                if self.retention_days > 0
                else None
            )
            doc_id = f"doc_{sha256[:12]}"
            record: dict[str, Any] = {
                "document_id": doc_id,
                "filename": safe_name,
                "source": source,
                "sha256": sha256,
                "size_bytes": len(file_bytes),
                "status": "queued",
                "chunk_count": None,
                "summary": None,
                "pii_redacted_count": 0,
                "owner_id": owner_id,
                "visibility": visibility if visibility in {"private", "shared"} else "private",
                "allowed_users": [owner_id],
                "error": None,
                "uploaded_at": _to_iso(now),
                "expires_at": expires_at,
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

    def index_document_async(self, doc_id: str, file_path: Path) -> None:
        """Enqueue document for serialized background ingestion (safe for 10-15 PDFs)."""
        self._ensure_worker()
        self._queue.put((doc_id, file_path))

    def index_document(self, doc_id: str, file_path: Path) -> None:
        """Chunk, mask PII BEFORE embedding, embed in batches, and auto-summarize."""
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

            if len(new_chunks) > MAX_CHUNKS_PER_DOC:
                raise ValueError(
                    f"'{file_path.name}' produced {len(new_chunks)} chunks, "
                    f"exceeding the {MAX_CHUNKS_PER_DOC}-chunk per-document limit."
                )

            # Mask PII BEFORE embedding or summarizing
            redacted_total = 0
            if MASK_PII_BEFORE_EMBEDDING:
                for chunk in new_chunks:
                    masked_text, counts = mask_pii(chunk["text"])
                    chunk["text"] = masked_text
                    redacted_total += sum(counts.values())

            with self._lock:
                self._update_document_locked(
                    doc_id,
                    status="embedding",
                    pii_redacted_count=redacted_total,
                )
                self._persist_locked()

            # Auto-summarize uploaded PDFs (or all uploads when enabled) before final commit
            summary_text: str | None = None
            if self.auto_summarize and file_path.suffix.lower() == ".pdf":
                try:
                    summary_text, _ = summarize_chunks(
                        new_chunks,
                        title=file_path.name,
                        client=self.client,
                    )
                except Exception:  # noqa: BLE001
                    # Keep upload succeeding even if summarization fails; fallback to lead excerpt
                    summary_text = new_chunks[0]["text"][:320].strip()

            if summary_text:
                new_chunks.append(
                    {
                        "chunk_id": 0,
                        "document_id": doc_id,
                        "source": _format_source(file_path),
                        "page": None,
                        "chunk_index": len(new_chunks),
                        "is_summary": True,
                        "text": f"Document Summary ({file_path.name}):\n{summary_text}",
                    }
                )

            texts = [chunk["text"] for chunk in new_chunks]
            new_vectors = embed_texts(
                texts,
                client=self.client,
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
                    summary=summary_text,
                    pii_redacted_count=redacted_total,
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

    # --- Deletion & Data Retention ---

    def delete_document(self, doc_id: str, user_id: str | None = None) -> bool:
        """Delete a document and its associated chunks, vectors, and source file."""
        with self._lock:
            target = self.get_document(doc_id, user_id=user_id)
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

    def clear_all(self, user_id: str | None = None) -> None:
        """Delete all documents (or only those authorized for user_id) and their vectors."""
        with self._lock:
            if not user_id:
                for file_path in discover_note_files(self.notes_dir):
                    file_path.unlink(missing_ok=True)
                self._documents = []
                self._chunks = []
                self._vectors = np.empty((0, 0), dtype=np.float32)
                self._persist_locked()
                return

            to_delete = [
                doc["document_id"]
                for doc in self._documents
                if is_document_authorized(doc, user_id)
            ]
            for doc_id in to_delete:
                self.delete_document(doc_id, user_id=user_id)

    def purge_expired_documents(self, now: datetime | None = None) -> int:
        """Delete documents past expires_at along with their vectors and source files."""
        current = now or _utc_now()
        purged = 0
        with self._lock:
            expired_ids: list[str] = []
            for doc in self._documents:
                exp = _parse_iso(doc.get("expires_at"))
                if exp is not None and exp <= current:
                    expired_ids.append(doc["document_id"])
            for doc_id in expired_ids:
                if self.delete_document(doc_id):
                    purged += 1
        return purged

    # --- Session Chat History ---

    def get_chat_history(self, session_id: str) -> list[dict[str, Any]]:
        """Return persisted chat messages for session_id."""
        with self._lock:
            return [dict(m) for m in self._chats.get(session_id, [])]

    def append_chat_messages(
        self, session_id: str, new_messages: list[dict[str, Any]]
    ) -> None:
        """Append messages to session chat history and persist encrypted."""
        if not session_id:
            return
        with self._lock:
            history = self._chats.setdefault(session_id, [])
            history.extend(new_messages)
            if len(history) > 100:
                self._chats[session_id] = history[-100:]
            self._persist_locked()

    def clear_chat_history(self, session_id: str) -> None:
        """Clear persisted chat history for session_id."""
        with self._lock:
            if session_id in self._chats:
                del self._chats[session_id]
                self._persist_locked()

    # --- Startup Sync ---

    def sync_notes_dir(self) -> None:
        """Adopt pre-indexed chunks or queue untracked files in notes_dir."""
        files = discover_note_files(self.notes_dir)
        pending: list[tuple[str, Path]] = []

        with self._lock:
            changed = False
            now = _utc_now()
            expires_at = (
                _to_iso(now + timedelta(days=self.retention_days))
                if self.retention_days > 0
                else None
            )
            for file_path in files:
                file_bytes = file_path.read_bytes()
                sha256 = compute_sha256(file_bytes)
                source = _format_source(file_path)
                existing = next(
                    (d for d in self._documents if d.get("sha256") == sha256),
                    None,
                )
                if existing is not None:
                    if existing.get("status") in {"queued", "chunking", "embedding"}:
                        pending.append((existing["document_id"], file_path))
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
                            "summary": None,
                            "pii_redacted_count": 0,
                            "owner_id": DEFAULT_USER_ID,
                            "visibility": "shared",
                            "allowed_users": [DEFAULT_USER_ID],
                            "error": None,
                            "uploaded_at": _to_iso(now),
                            "expires_at": expires_at,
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
                            "status": "queued",
                            "chunk_count": None,
                            "summary": None,
                            "pii_redacted_count": 0,
                            "owner_id": DEFAULT_USER_ID,
                            "visibility": "shared",
                            "allowed_users": [DEFAULT_USER_ID],
                            "error": None,
                            "uploaded_at": _to_iso(now),
                            "expires_at": expires_at,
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
