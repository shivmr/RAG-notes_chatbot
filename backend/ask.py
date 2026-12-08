"""Grounded CLI and API Q&A powered by retriever.py and Gemini."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from typing import Any

from google.genai import types

from config import GENERATION_MODEL as CONFIG_GENERATION_MODEL
from index import DEFAULT_NOTES_DIR, build_index, create_genai_client
from retriever import (
    DEFAULT_DB_DIR,
    DEFAULT_MIN_SCORE,
    DEFAULT_TOP_K,
    load_index,
    retrieve,
)

GENERATION_MODEL: str = CONFIG_GENERATION_MODEL
NO_MATCH_RESPONSE: str = (
    "I cannot answer this because your selected notes do not cover this topic "
    "(no chunks met the similarity threshold)."
)
SYSTEM_PROMPT: str = (
    "You are a strict study-notes assistant. Answer the user's question ONLY "
    "using the numbered note excerpts provided ([1], [2], ...). Do NOT use outside "
    "knowledge, assumptions, or speculation. Cite the supporting passage numbers "
    "inline like [1] or [2] after claims they support. If the provided excerpts do "
    "not contain enough information to answer, state explicitly that the notes do "
    "not cover the topic."
)


def _format_page(page: int | None) -> str:
    """Format an optional 1-based page number for display."""
    return f"page {page}" if page is not None else "page N/A"


def format_context(chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks with [N] citation IDs, source, page, and chunk index."""
    sections: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        source = str(chunk.get("source", "unknown"))
        page_label = _format_page(chunk.get("page"))
        chunk_idx = chunk.get("chunk_index", chunk.get("chunk_id", idx - 1))
        score = float(chunk.get("score", 0.0))
        text = str(chunk.get("text", "")).strip()
        sections.append(
            f"[{idx}] source: {source} | {page_label} | chunk {chunk_idx} | score: {score:.4f}\n"
            f"{text}"
        )
    return "\n\n".join(sections)


def build_prompt(question: str, chunks: list[dict[str, Any]]) -> str:
    """Build a grounded prompt combining numbered note excerpts and the question."""
    context = format_context(chunks)
    return (
        "Answer the question strictly using the numbered note excerpts below, "
        "and cite excerpt numbers inline (for example [1], [2]).\n\n"
        f"Note Excerpts:\n{context}\n\n"
        f"Question: {question.strip()}"
    )


def format_citations(chunks: list[dict[str, Any]]) -> str:
    """Format a citation list showing citation ID, source, page, and score."""
    lines = ["Sources:"]
    for idx, chunk in enumerate(chunks, start=1):
        source = str(chunk.get("source", "unknown"))
        page_label = _format_page(chunk.get("page"))
        score = float(chunk.get("score", 0.0))
        lines.append(f"[{idx}] {source} ({page_label}, score: {score:.4f})")
    return "\n".join(lines)


def format_response(answer: str, matches: list[dict[str, Any]]) -> str:
    """Combine the generated answer with formatted source citations when present."""
    if not matches:
        return answer
    return f"{answer}\n\n{format_citations(matches)}"


def list_indexed_sources(db_dir: Path | str = DEFAULT_DB_DIR) -> list[tuple[str, int]]:
    """Return sorted (source, chunk_count) pairs from the persisted index."""
    _, chunks = load_index(db_dir=db_dir)
    counts = Counter(str(chunk.get("source", "unknown")) for chunk in chunks)
    return sorted(counts.items())


def answer_question(
    question: str,
    client: Any | None = None,
    db_dir: Path | str = DEFAULT_DB_DIR,
    top_k: int = DEFAULT_TOP_K,
    min_score: float = DEFAULT_MIN_SCORE,
    model: str = GENERATION_MODEL,
    env_path: Path | None = None,
    document_ids: list[str] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Retrieve matching chunks and generate a grounded, cited answer via Gemini."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question must not be empty.")

    active_client = (
        client if client is not None else create_genai_client(env_path=env_path)
    )
    matches = retrieve(
        query=cleaned_question,
        top_k=top_k,
        min_score=min_score,
        db_dir=db_dir,
        client=active_client,
        env_path=env_path,
        document_ids=document_ids,
    )
    if not matches:
        return NO_MATCH_RESPONSE, []

    prompt = build_prompt(cleaned_question, matches)
    response = active_client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.2,
        ),
    )
    answer_text = (getattr(response, "text", None) or "").strip()
    if not answer_text:
        raise RuntimeError(f"Model {model} returned an empty response.")

    return answer_text, matches


def _handle_command(
    command: str,
    notes_dir: Path,
    db_dir: Path,
    client: Any | None,
    env_path: Path | None,
) -> tuple[bool, Any | None]:
    """Handle interactive slash commands; returns (should_continue, client)."""
    normalized = command.strip().lower()
    if normalized == "/exit":
        return False, client

    if normalized == "/sources":
        try:
            sources = list_indexed_sources(db_dir=db_dir)
        except FileNotFoundError as exc:
            print(f"Error: {exc}")
            return True, client

        if not sources:
            print("No chunks indexed yet.")
        else:
            print("Indexed sources:")
            for source, count in sources:
                print(f"- {source} ({count} chunks)")
        return True, client

    if normalized == "/reindex":
        active_client = (
            client if client is not None else create_genai_client(env_path=env_path)
        )
        vectors, chunks = build_index(
            notes_dir=notes_dir,
            db_dir=db_dir,
            client=active_client,
            env_path=env_path,
        )
        print(f"Reindexed {len(chunks)} chunks (vectors shape: {vectors.shape}).")
        return True, active_client

    print(f"Unknown command: {command}. Available commands: /reindex, /sources, /exit")
    return True, client


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse optional one-shot CLI question arguments."""
    parser = argparse.ArgumentParser(
        description="Ask questions grounded in your local notes."
    )
    parser.add_argument(
        "question",
        nargs="*",
        help="Optional question to answer non-interactively.",
    )
    return parser.parse_args(argv)


def run_cli(
    argv: list[str] | None = None,
    notes_dir: Path | str = DEFAULT_NOTES_DIR,
    db_dir: Path | str = DEFAULT_DB_DIR,
    client: Any | None = None,
    env_path: Path | None = None,
) -> int:
    """Run one-shot CLI Q&A or the interactive terminal loop."""
    args = _parse_args(argv)
    notes_path = Path(notes_dir)
    db_path = Path(db_dir)
    active_client = client

    if args.question:
        question = " ".join(args.question).strip()
        try:
            if active_client is None:
                active_client = create_genai_client(env_path=env_path)
            answer, matches = answer_question(
                question=question,
                client=active_client,
                db_dir=db_path,
                env_path=env_path,
            )
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        print(format_response(answer, matches))
        return 0

    print("Notes RAG CLI ready. Commands: /reindex, /sources, /exit")
    while True:
        try:
            user_input = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_input:
            continue

        if user_input.startswith("/"):
            try:
                should_continue, active_client = _handle_command(
                    user_input,
                    notes_dir=notes_path,
                    db_dir=db_path,
                    client=active_client,
                    env_path=env_path,
                )
            except (FileNotFoundError, RuntimeError, ValueError) as exc:
                print(f"Error: {exc}")
                continue
            if not should_continue:
                break
            continue

        try:
            if active_client is None:
                active_client = create_genai_client(env_path=env_path)
            answer, matches = answer_question(
                question=user_input,
                client=active_client,
                db_dir=db_path,
                env_path=env_path,
            )
            print(format_response(answer, matches))
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            print(f"Error: {exc}")

    return 0


def main() -> None:
    """CLI entry point."""
    raise SystemExit(run_cli())


if __name__ == "__main__":
    main()
