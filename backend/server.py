"""Zero-framework HTTP/HTTPS API server for the Ask Your Notes RAG backend."""

import argparse
from email.parser import BytesParser
from email.policy import default
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import ssl
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from api_client import ApiCallError, USAGE_MONITOR
from ask import NO_MATCH_RESPONSE, answer_question
from chunker import SUPPORTED_EXTENSIONS
from config import (
    API_HOST,
    API_PORT,
    CORS_ORIGINS,
    DB_DIR,
    DEFAULT_USER_ID,
    ENCRYPTION_AT_REST,
    MASK_PII_BEFORE_EMBEDDING,
    MAX_FILE_SIZE_BYTES,
    NOTES_DIR,
    TLS_CERT_FILE,
    TLS_KEY_FILE,
)
from store import DocumentStore
from study import generate_flashcards, summarize_chunks

DEFAULT_HOST: str = API_HOST
DEFAULT_PORT: int = API_PORT
MAX_UPLOAD_BYTES: int = MAX_FILE_SIZE_BYTES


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


def _format_sources(matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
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


def make_handler(store: DocumentStore) -> type[BaseHTTPRequestHandler]:
    """Create a request handler class bound to the given DocumentStore."""

    class RagRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            print(f"[backend] {self.address_string()} - {format % args}")

        def _get_user_id(self) -> str:
            raw = self.headers.get("X-User-Id", "").strip()
            return raw or DEFAULT_USER_ID

        def _send_cors_headers(self) -> None:
            allow_origin = _resolve_cors_origin(self.headers.get("Origin"))
            self.send_header("Access-Control-Allow-Origin", allow_origin)
            self.send_header("Vary", "Origin")
            self.send_header(
                "Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS"
            )
            self.send_header(
                "Access-Control-Allow-Headers", "Content-Type, X-User-Id, X-Visibility"
            )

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

        def _read_json_body(self) -> dict[str, Any]:
            body = self._read_body()
            data = json.loads(body.decode("utf-8")) if body else {}
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object.")
            return data

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            user_id = self._get_user_id()

            if path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        **store.get_stats(user_id=user_id),
                        "encryption_at_rest": ENCRYPTION_AT_REST,
                        "pii_masking": MASK_PII_BEFORE_EMBEDDING,
                        "usage": USAGE_MONITOR.snapshot(),
                    },
                )
                return

            if path == "/usage":
                self._send_json(HTTPStatus.OK, USAGE_MONITOR.snapshot())
                return

            if path == "/documents":
                self._send_json(
                    HTTPStatus.OK, {"documents": store.list_documents(user_id=user_id)}
                )
                return

            if path.startswith("/documents/") and path.endswith("/status"):
                doc_id = unquote(path[len("/documents/") : -len("/status")].strip("/"))
                doc = store.get_document(doc_id, user_id=user_id)
                if doc is None:
                    self._send_json(
                        HTTPStatus.NOT_FOUND,
                        {"detail": f"Document '{doc_id}' was not found or unauthorized."},
                    )
                    return
                self._send_json(HTTPStatus.OK, doc)
                return

            if path == "/chat/history":
                params = parse_qs(parsed.query)
                session_id = (params.get("session_id") or [""])[0].strip()
                if not session_id:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"detail": "session_id query parameter is required."},
                    )
                    return
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "session_id": session_id,
                        "messages": store.get_chat_history(session_id),
                    },
                )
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
            if path == "/study/summarize":
                self._handle_summarize()
                return
            if path == "/study/flashcards":
                self._handle_flashcards()
                return
            if path == "/admin/purge-expired":
                purged = store.purge_expired_documents()
                self._send_json(HTTPStatus.OK, {"purged": purged})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"detail": "Endpoint not found."})

        def do_DELETE(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            user_id = self._get_user_id()

            if path == "/chat/history":
                params = parse_qs(parsed.query)
                session_id = (params.get("session_id") or [""])[0].strip()
                if session_id:
                    store.clear_chat_history(session_id)
                self._send_json(HTTPStatus.OK, {"cleared": True})
                return

            if path == "/documents":
                store.clear_all(user_id=user_id)
                self._send_json(HTTPStatus.OK, {"cleared": True})
                return

            if path.startswith("/documents/"):
                doc_id = unquote(path[len("/documents/") :].strip("/"))
                if not doc_id or "/" in doc_id:
                    self._send_json(
                        HTTPStatus.NOT_FOUND, {"detail": "Endpoint not found."}
                    )
                    return
                if not store.delete_document(doc_id, user_id=user_id):
                    self._send_json(
                        HTTPStatus.NOT_FOUND,
                        {"detail": f"Document '{doc_id}' was not found or unauthorized."},
                    )
                    return
                self._send_json(
                    HTTPStatus.OK, {"deleted": True, "document_id": doc_id}
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"detail": "Endpoint not found."})

        def _handle_upload(self) -> None:
            user_id = self._get_user_id()
            visibility = self.headers.get("X-Visibility", "private").strip().lower()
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
                    {"detail": f"File '{safe_name}' exceeds the upload size limit."},
                )
                return

            try:
                record, dup_info, saved_path = store.prepare_upload(
                    safe_name,
                    file_bytes,
                    owner_id=user_id,
                    visibility=visibility,
                )
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"detail": str(exc)})
                return

            if saved_path is None:
                self._send_json(HTTPStatus.OK, {**record, **dup_info})
                return

            store.index_document_async(record["document_id"], saved_path)
            self._send_json(HTTPStatus.ACCEPTED, {**record, **dup_info})

        def _parse_doc_ids(self, payload: dict[str, Any]) -> list[str] | None:
            raw_doc_ids = payload.get("document_ids")
            if raw_doc_ids is None:
                return None
            if not isinstance(raw_doc_ids, list):
                raise ValueError("document_ids must be a list of strings.")
            return [str(item) for item in raw_doc_ids]

        def _handle_query(self) -> None:
            user_id = self._get_user_id()
            try:
                payload = self._read_json_body()
                document_ids = self._parse_doc_ids(payload)
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"detail": str(exc)})
                return

            question = str(payload.get("question", "")).strip()
            if not question:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"detail": "Question must not be empty."},
                )
                return

            session_id = str(payload.get("session_id", "")).strip()
            history = store.get_chat_history(session_id) if session_id else None

            try:
                answer_text, matches = answer_question(
                    question=question,
                    db_dir=store.db_dir,
                    client=store.client,
                    document_ids=document_ids,
                    user_id=user_id,
                    history=history,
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
            except ApiCallError as exc:
                status = (
                    HTTPStatus.TOO_MANY_REQUESTS
                    if exc.category == "rate_limit"
                    else HTTPStatus.BAD_GATEWAY
                )
                self._send_json(status, {"detail": str(exc)})
                return
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"detail": str(exc) or "Failed to generate an answer."},
                )
                return

            sources = _format_sources(matches)
            if not sources and not answer_text:
                answer_text = NO_MATCH_RESPONSE

            if session_id:
                store.append_chat_messages(
                    session_id,
                    [
                        {"role": "user", "content": question},
                        {
                            "role": "assistant",
                            "content": answer_text,
                            "sources": sources,
                        },
                    ],
                )

            self._send_json(
                HTTPStatus.OK,
                {"answer": answer_text, "sources": sources},
            )

        def _handle_summarize(self) -> None:
            user_id = self._get_user_id()
            try:
                payload = self._read_json_body()
                document_ids = self._parse_doc_ids(payload)
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"detail": str(exc)})
                return

            chunks = store.get_chunks_for_documents(
                document_ids=document_ids, user_id=user_id
            )
            if not chunks:
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "summary": "No authorized ready documents are available to summarize.",
                        "sources": [],
                    },
                )
                return

            title = (
                "the selected document"
                if document_ids and len(document_ids) == 1
                else "the selected documents"
            )
            try:
                summary_text, sampled = summarize_chunks(
                    chunks, title=title, client=store.client
                )
            except ApiCallError as exc:
                self._send_json(HTTPStatus.BAD_GATEWAY, {"detail": str(exc)})
                return
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"detail": str(exc) or "Summarization failed."},
                )
                return

            self._send_json(
                HTTPStatus.OK,
                {"summary": summary_text, "sources": _format_sources(sampled)},
            )

        def _handle_flashcards(self) -> None:
            user_id = self._get_user_id()
            try:
                payload = self._read_json_body()
                document_ids = self._parse_doc_ids(payload)
                count = int(payload.get("count", 5))
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"detail": str(exc)})
                return

            chunks = store.get_chunks_for_documents(
                document_ids=document_ids, user_id=user_id
            )
            if not chunks:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"detail": "No authorized ready documents available for flashcards."},
                )
                return

            try:
                cards, sampled = generate_flashcards(
                    chunks, count=count, client=store.client
                )
            except ApiCallError as exc:
                self._send_json(HTTPStatus.BAD_GATEWAY, {"detail": str(exc)})
                return
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"detail": str(exc) or "Flashcard generation failed."},
                )
                return

            self._send_json(
                HTTPStatus.OK,
                {"flashcards": cards, "sources": _format_sources(sampled)},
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
    """Create a configured HTTP/HTTPS ThreadingHTTPServer backed by DocumentStore."""
    store = DocumentStore(notes_dir=notes_dir, db_dir=db_dir, client=client)
    if sync_on_start:
        store.sync_notes_dir_async()
    server = ThreadingHTTPServer((host, port), make_handler(store))

    if TLS_CERT_FILE and TLS_KEY_FILE:
        cert_path = Path(TLS_CERT_FILE)
        key_path = Path(TLS_KEY_FILE)
        if cert_path.exists() and key_path.exists():
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
            server.socket = ctx.wrap_socket(server.socket, server_side=True)

    return server


def main() -> None:
    """CLI entry point to start the RAG backend server."""
    parser = argparse.ArgumentParser(description="Run the RAG backend server.")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()

    scheme = "https" if (TLS_CERT_FILE and TLS_KEY_FILE) else "http"
    server = create_server(host=args.host, port=args.port)
    print(f"RAG backend listening on {scheme}://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down RAG backend.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
