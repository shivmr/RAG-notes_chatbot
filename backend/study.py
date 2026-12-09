"""Document summarization (auto & on-demand) and flashcard generation."""

import json
import re
from typing import Any

from google.genai import types

from api_client import KeyManager, USAGE_MONITOR, call_with_resilience
from ask import format_context
from config import GENERATION_MODEL, GENERATION_TEMPERATURE


def _select_representative_chunks(
    chunks: list[dict[str, Any]],
    max_chunks: int = 10,
) -> list[dict[str, Any]]:
    """Evenly sample up to max_chunks from a document or set of documents."""
    if len(chunks) <= max_chunks:
        return list(chunks)
    step = len(chunks) / max_chunks
    return [chunks[int(i * step)] for i in range(max_chunks)]


def summarize_chunks(
    chunks: list[dict[str, Any]],
    title: str = "selected documents",
    client: Any | None = None,
    model: str = GENERATION_MODEL,
) -> tuple[str, list[dict[str, Any]]]:
    """Generate a concise, grounded summary with inline citations [1], [2]."""
    if not chunks:
        return (
            "No text chunks are available to summarize for the selected documents.",
            [],
        )

    sampled = _select_representative_chunks(chunks, max_chunks=10)
    for idx, chunk in enumerate(sampled, start=1):
        chunk = dict(chunk)
        chunk.setdefault("score", 1.0)
        sampled[idx - 1] = chunk

    context = format_context(sampled)
    prompt = (
        f"Provide a clear, structured 4-6 bullet point summary of {title} "
        "strictly using the numbered note excerpts below. Cite excerpt numbers "
        "inline like [1], [2]. Do not add outside information.\n\n"
        f"Note Excerpts:\n{context}"
    )

    key_manager = None if client is not None else KeyManager()
    response = call_with_resilience(
        lambda active: active.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "Summarize strictly from the provided numbered excerpts and "
                    "cite passage numbers inline."
                ),
                temperature=GENERATION_TEMPERATURE,
            ),
        ),
        client=client,
        key_manager=key_manager,
    )
    summary_text = (getattr(response, "text", None) or "").strip()
    if not summary_text:
        raise RuntimeError("Summarization returned an empty response.")

    USAGE_MONITOR.record_generate(prompt, summary_text)
    return summary_text, sampled


def _parse_flashcard_json(raw_text: str) -> list[dict[str, Any]]:
    """Extract JSON array of flashcards from model output."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]

    data = json.loads(cleaned)
    if not isinstance(data, list):
        raise ValueError("Expected a JSON list of flashcards.")

    cards: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        q = str(item.get("question", "")).strip()
        a = str(item.get("answer", "")).strip()
        if q and a:
            cards.append(
                {
                    "question": q,
                    "answer": a,
                    "citation_id": item.get("citation_id"),
                }
            )
    return cards


def generate_flashcards(
    chunks: list[dict[str, Any]],
    count: int = 5,
    client: Any | None = None,
    model: str = GENERATION_MODEL,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate grounded Q&A flashcards from document chunks."""
    if not chunks:
        return [], []

    clamped_count = max(1, min(count, 12))
    sampled = _select_representative_chunks(chunks, max_chunks=10)
    for idx, chunk in enumerate(sampled):
        c = dict(chunk)
        c.setdefault("score", 1.0)
        sampled[idx] = c

    context = format_context(sampled)
    prompt = (
        f"Create {clamped_count} study flashcards strictly from the numbered note "
        "excerpts below. Return ONLY a JSON array of objects with keys "
        '"question", "answer", and "citation_id" (the integer excerpt number).\n\n'
        f"Note Excerpts:\n{context}"
    )

    key_manager = None if client is not None else KeyManager()
    response = call_with_resilience(
        lambda active: active.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You generate accurate study flashcards strictly from the "
                    "provided excerpts. Output valid JSON only."
                ),
                temperature=GENERATION_TEMPERATURE,
            ),
        ),
        client=client,
        key_manager=key_manager,
    )
    raw_text = (getattr(response, "text", None) or "").strip()
    USAGE_MONITOR.record_generate(prompt, raw_text)

    cards = _parse_flashcard_json(raw_text)
    enriched: list[dict[str, Any]] = []
    for card in cards:
        cid = card.get("citation_id")
        src = None
        if isinstance(cid, int) and 1 <= cid <= len(sampled):
            src = sampled[cid - 1]
        elif sampled:
            src = sampled[0]
            cid = 1
        enriched.append(
            {
                "question": card["question"],
                "answer": card["answer"],
                "citation_id": cid,
                "source": src.get("source") if src else None,
                "page": src.get("page") if src else None,
            }
        )
    return enriched, sampled
