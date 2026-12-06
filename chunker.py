"""Document ingestion and sliding-window text chunking for local notes."""

from pathlib import Path
from typing import Any

from pypdf import PdfReader

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".md", ".txt", ".pdf"})
DEFAULT_CHUNK_SIZE: int = 500
DEFAULT_CHUNK_OVERLAP: int = 100


def _validate_chunk_params(chunk_size: int, overlap: int) -> None:
    """Validate sliding-window size and overlap parameters."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            f"overlap must satisfy 0 <= overlap < chunk_size ({chunk_size}), got {overlap}"
        )


def split_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping character-window chunks."""
    _validate_chunk_params(chunk_size, overlap)

    if not text or not text.strip():
        return []

    step = chunk_size - overlap
    chunks: list[str] = []
    text_length = len(text)

    for start in range(0, text_length, step):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        if end >= text_length:
            break

    return chunks


def extract_document_segments(file_path: Path) -> list[tuple[int | None, str]]:
    """Extract (page, text) segments from a .md, .txt, or .pdf file."""
    suffix = file_path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return [(None, file_path.read_text(encoding="utf-8-sig", errors="replace"))]

    if suffix == ".pdf":
        reader = PdfReader(file_path)
        return [
            (page_num, page.extract_text() or "")
            for page_num, page in enumerate(reader.pages, start=1)
        ]

    raise ValueError(f"Unsupported file extension: {file_path.suffix}")


def discover_note_files(notes_dir: Path) -> list[Path]:
    """Recursively find supported note files sorted deterministically."""
    if not notes_dir.exists() or not notes_dir.is_dir():
        return []

    return sorted(
        path
        for path in notes_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def chunk_notes(
    notes_dir: Path | str = Path("notes"),
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Scan notes_dir recursively and return chunk dicts with metadata."""
    _validate_chunk_params(chunk_size, overlap)
    root = Path(notes_dir)
    chunks: list[dict[str, Any]] = []
    chunk_id = 0

    for file_path in discover_note_files(root):
        source = file_path.as_posix()
        for page, segment_text in extract_document_segments(file_path):
            for chunk_body in split_text(
                segment_text, chunk_size=chunk_size, overlap=overlap
            ):
                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "source": source,
                        "page": page,
                        "text": chunk_body,
                    }
                )
                chunk_id += 1

    return chunks
