"""Document ingestion and sentence-aware sliding-window text chunking."""

from pathlib import Path
from typing import Any

from pypdf import PdfReader

from config import CHUNK_OVERLAP, CHUNK_SIZE, NOTES_DIR, PROJECT_ROOT

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".md", ".txt", ".pdf"})
DEFAULT_CHUNK_SIZE: int = CHUNK_SIZE
DEFAULT_CHUNK_OVERLAP: int = CHUNK_OVERLAP
DEFAULT_NOTES_DIR: Path = NOTES_DIR


def _format_source(file_path: Path) -> str:
    """Return a clean repo-relative POSIX path when inside PROJECT_ROOT."""
    try:
        return file_path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return file_path.as_posix()


def _validate_chunk_params(chunk_size: int, overlap: int) -> None:
    """Validate sliding-window size and overlap parameters."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            f"overlap must satisfy 0 <= overlap < chunk_size ({chunk_size}), got {overlap}"
        )


def _find_clean_cut(text: str, start: int, end: int) -> int:
    """Snap end backward to a sentence or paragraph break when nearby."""
    min_cut = start + max(1, int((end - start) * 0.65))
    window = text[min_cut:end]
    for sep in ("\n\n", ". ", "? ", "! ", "\n"):
        pos = window.rfind(sep)
        if pos != -1:
            return min_cut + pos + len(sep)
    return end


def split_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping character windows without cutting mid-sentence when avoidable."""
    _validate_chunk_params(chunk_size, overlap)

    if not text or not text.strip():
        return []

    chunks: list[str] = []
    text_length = len(text)
    start = 0

    while start < text_length:
        raw_end = min(text_length, start + chunk_size)
        end = raw_end if raw_end >= text_length else _find_clean_cut(text, start, raw_end)
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        if end >= text_length:
            break
        start = max(start + 1, end - overlap)

    return chunks


def extract_document_segments(file_path: Path) -> list[tuple[int | None, str]]:
    """Extract (page, text) segments from a .md, .txt, or .pdf file."""
    suffix = file_path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return [(None, file_path.read_text(encoding="utf-8-sig", errors="replace"))]

    if suffix == ".pdf":
        try:
            reader = PdfReader(file_path)
            if getattr(reader, "is_encrypted", False):
                raise ValueError(
                    f"PDF '{file_path.name}' is password-protected and cannot be read."
                )
            return [
                (page_num, page.extract_text() or "")
                for page_num, page in enumerate(reader.pages, start=1)
            ]
        except ValueError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                f"Failed to parse PDF '{file_path.name}': {exc}"
            ) from exc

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


def chunk_file(
    file_path: Path,
    document_id: str | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    start_chunk_id: int = 0,
) -> list[dict[str, Any]]:
    """Extract and chunk a single document with source, page, and chunk_index metadata."""
    _validate_chunk_params(chunk_size, overlap)
    source = _format_source(file_path)
    chunks: list[dict[str, Any]] = []
    chunk_id = start_chunk_id
    chunk_index = 0

    for page, segment_text in extract_document_segments(file_path):
        for chunk_body in split_text(
            segment_text, chunk_size=chunk_size, overlap=overlap
        ):
            entry: dict[str, Any] = {
                "chunk_id": chunk_id,
                "source": source,
                "page": page,
                "chunk_index": chunk_index,
                "text": chunk_body,
            }
            if document_id is not None:
                entry["document_id"] = document_id
            chunks.append(entry)
            chunk_id += 1
            chunk_index += 1

    return chunks


def chunk_notes(
    notes_dir: Path | str = DEFAULT_NOTES_DIR,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Scan notes_dir recursively and return chunk dicts with metadata."""
    _validate_chunk_params(chunk_size, overlap)
    root = Path(notes_dir)
    chunks: list[dict[str, Any]] = []

    for file_path in discover_note_files(root):
        file_chunks = chunk_file(
            file_path,
            chunk_size=chunk_size,
            overlap=overlap,
            start_chunk_id=len(chunks),
        )
        chunks.extend(file_chunks)

    return chunks
