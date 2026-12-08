"""Zero-framework HTTP API server for the Ask Your Notes RAG backend."""

import argparse
from email.parser import BytesParser
from email.policy import default
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from ask import NO_MATCH_RESPONSE, answer_question
from chunker import SUPPORTED_EXTENSIONS
from config import API_HOST, API_PORT, CORS_ORIGINS, DB_DIR, NOTES_DIR
from store import DocumentStore

DEFAULT_HOST: str = API_HOST
DEFAULT_PORT: int = API_PORT
MAX_UPLOAD_BYTES: int = 25 * 1024 * 1024


def _parse_multipart_file(content_type: str, body: bytes) -> tuple[str, bytes]:
    """Extract (filename, payload_bytes) for the 'file' field from multipart/form-data."""
    header_block = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode(
        "utf-8"
    )
    message = BytesParser(policy=default).parsebytes(header_block + body)
    if not message.is_multipart():
        raise ValueError("Expected multipart/form-data request body.")

    for part in message.get_payload():
        field_name = part.get_param("name", header="content-disposition")
        filename = part.get_filename()
        if field_name == "file" and filename:
            payload = part.get_payload(decode=True)
            return filename, (b"" if payload is None else payload)

    raise ValueError("Missing uploaded 'file' field in multipart form data.")


def _resolve_cors_origin(request_origin: str | None) -> str:
    if "*" in CORS_ORIGINS:
        return "*"
    if request_origin and request_origin in CORS_ORIGINS:
        return request_origin
    return CORS_ORIGINS[0] if CORS_ORIGINS else "*"


def make_handler(store: DocumentStore) -> type[BaseHTTPRequestHandler]:
    """Create a request handler class bound to the given DocumentStore."""

    class RagRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            print(f"[backend] {self.address_string()} - {format % args}")

        def _send_cors_headers(self) -> None:
            allow_origin = _resolve_cors_origin(self.headers.get("Origin"))
            self.send_header("Access-Control-Allow-Origin", allow_origin)
            self.send_header("Vary", "Origin")
            self.send_header(
                "Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS"
            )
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_body(self) -> bytes:
            raw_length = self.headers.get("Content-Length")
            if raw_length is None:
                return b""
            length = int(raw_length)
            if length < 0 or length > MAX_UPLOAD_BYTES + 1024 * 1024:
                raise ValueError("Request body exceeds maximum allowed size.")
            return self.rfile.read(length)

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = urlparse(self.path).path.rstrip("/") or "/"
            if path == "/health":
                self._send_json(HTTPStatus.OK, {"status": "ok", **store.get_stats()})
                return

            if path == "/documents":
                self._send_json(HTTPStatus.OK, {"documents": store.list_documents()})
                return

            if path.startswith("/documents/") and path.endswith("/status"):
                doc_id = unquote(path[len("/documents/") : -len("/status")].strip("/"))
                doc = store.get_document(doc_id)
                if doc is None:
                    self._send_json(
                        HTTPStatus.NOT_FOUND,
                        {"detail": f"Document '{doc_id}' was not found."},
                    )
                    return
                self._send_json(HTTPStatus.OK, doc)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"detail": "Endpoint not found."})

        def do_POST(self) -> None:
            path = urlparse(self.path).path.rstrip("/") or "/"
            if path == "/documents":
                self._handle_upload()
                return
            if path == "/query":
                self._handle_query()
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"detail": "Endpoint not found."})

        def do_DELETE(self) -> None:
            path = urlparse(self.path).path.rstrip("/") or "/"
            if path == "/documents":
                store.clear_all()
                self._send_json(HTTPStatus.OK, {"cleared": True})
                return

            if path.startswith("/documents/"):
                doc_id = unquote(path[len("/documents/") :].strip("/"))
                if not doc_id or "/" in doc_id:
                    self._send_json(
                        HTTPStatus.NOT_FOUND, {"detail": "Endpoint not found."}
                    )
                    return
                if not store.delete_document(doc_id):
                    self._send_json(
                        HTTPStatus.NOT_FOUND,
                        {"detail": f"Document '{doc_id}' was not found."},
                    )
                    return
                self._send_json(
                    HTTPStatus.OK, {"deleted": True, "document_id": doc_id}
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"detail": "Endpoint not found."})

        def _handle_upload(self) -> None:
            content_type = self.headers.get("Content-Type", "")
            if "multipart/form-data" not in content_type.lower():
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"detail": "Upload must use multipart/form-data."},
                )
                return

            try:
                body = self._read_body()
                raw_filename, file_bytes = _parse_multipart_file(content_type, body)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"detail": str(exc)})
                return

            safe_name = Path(raw_filename).name
            if not safe_name:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"detail": "Uploaded filename is invalid."},
                )
                return

            suffix = Path(safe_name).suffix.lower()
            if suffix not in SUPPORTED_EXTENSIONS:
                allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {
                        "detail": f"Unsupported file type '{suffix or 'none'}'. Allowed: {allowed}."
                    },
                )
                return

            if not file_bytes:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"detail": f"Uploaded file '{safe_name}' is empty."},
                )
                return

            if len(file_bytes) > MAX_UPLOAD_BYTES:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"detail": f"File '{safe_name}' exceeds the 25 MB limit."},
                )
                return

            record, dup_info, saved_path = store.prepare_upload(safe_name, file_bytes)
            if saved_path is None:
                self._send_json(HTTPStatus.OK, {**record, **dup_info})
                return

            store.index_document_async(record["document_id"], saved_path)
            self._send_json(HTTPStatus.ACCEPTED, {**record, **dup_info})

        def _handle_query(self) -> None:
            try:
                body = self._read_body()
                payload = json.loads(body.decode("utf-8")) if body else {}
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"detail": "Request body must be valid JSON."},
                )
                return

            question = str(payload.get("question", "")).strip()
            if not question:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"detail": "Question must not be empty."},
                )
                return

            raw_doc_ids = payload.get("document_ids")
            document_ids: list[str] | None = None
            if raw_doc_ids is not None:
                if not isinstance(raw_doc_ids, list):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"detail": "document_ids must be a list of strings."},
                    )
                    return
                document_ids = [str(item) for item in raw_doc_ids]

            try:
                answer_text, matches = answer_question(
                    question=question,
                    db_dir=store.db_dir,
                    client=store.client,
                    document_ids=document_ids,
                )
            except FileNotFoundError:
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "answer": (
                            "No documents have been indexed yet. Please upload a "
                            "document first so I can answer from your notes."
                        ),
                        "sources": [],
                    },
                )
                return
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"detail": str(exc) or "Failed to generate an answer."},
                )
                return

            sources = [
                {
                    "citation_id": idx,
                    "document_id": match.get("document_id"),
                    "source": match.get("source", "unknown"),
                    "page": match.get("page"),
                    "chunk_index": match.get("chunk_index", match.get("chunk_id")),
                    "score": round(float(match.get("score", 0.0)), 4),
                    "text": match.get("text", ""),
                }
                for idx, match in enumerate(matches, start=1)
            ]
            if not sources and not answer_text:
                answer_text = NO_MATCH_RESPONSE

            self._send_json(
                HTTPStatus.OK,
                {"answer": answer_text, "sources": sources},
            )

    return RagRequestHandler


def create_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    notes_dir: Path = NOTES_DIR,
    db_dir: Path = DB_DIR,
    client: Any | None = None,
    sync_on_start: bool = True,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer backed by DocumentStore."""
    store = DocumentStore(notes_dir=notes_dir, db_dir=db_dir, client=client)
    if sync_on_start:
        store.sync_notes_dir_async()
    return ThreadingHTTPServer((host, port), make_handler(store))


def main() -> None:
    """CLI entry point to start the RAG backend HTTP server."""
    parser = argparse.ArgumentParser(description="Run the RAG backend HTTP server.")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()

    server = create_server(host=args.host, port=args.port)
    print(f"RAG backend listening on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down RAG backend.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
