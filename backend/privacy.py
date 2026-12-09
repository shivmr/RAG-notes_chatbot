"""PII detection and masking applied BEFORE embedding or LLM calls."""

import re

# Ordered from most specific structured identifiers to contextual names.
_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_AADHAR_OR_ID_NUM_RE = re.compile(r"\b\d{4}[\s-]\d{4}[\s-]\d{4}\b")
_LABELED_ID_RE = re.compile(
    r"(?i)\b(id|roll\s*no|student\s*id|employee\s*id|passport|license)\s*[:#-]?\s*([A-Z0-9-]{5,20})\b"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)"
)
_LABELED_NAME_RE = re.compile(
    r"(?i)\b(name|student\s*name|author|patient|instructor|submitted\s*by)\s*[:\-]\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})"
)
_TITLE_NAME_RE = re.compile(
    r"\b(?:Mr\.|Mrs\.|Ms\.|Dr\.|Prof\.)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}"
)


def _looks_like_card_number(candidate: str) -> bool:
    digits = [int(ch) for ch in candidate if ch.isdigit()]
    if not (13 <= len(digits) <= 19):
        return False
    # Luhn check to avoid false positives on long plain numbers
    checksum = 0
    parity = len(digits) % 2
    for idx, digit in enumerate(digits):
        if idx % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


def mask_pii(text: str) -> tuple[str, dict[str, int]]:
    """
    Mask sensitive personal information in text before embedding.

    Returns (masked_text, counts_by_category).
    """
    if not text:
        return text, {}

    counts: dict[str, int] = {}

    def _bump(cat: str, n: int = 1) -> None:
        if n > 0:
            counts[cat] = counts.get(cat, 0) + n

    # 1. Card numbers (Luhn-verified)
    def _replace_card(match: re.Match[str]) -> str:
        raw = match.group(0)
        if _looks_like_card_number(raw):
            _bump("card")
            return "[CARD_REDACTED]"
        return raw

    masked = _CARD_RE.sub(_replace_card, text)

    # 2. SSNs & 12-digit grouped IDs
    masked, n = _SSN_RE.subn("[ID_REDACTED]", masked)
    _bump("id", n)
    masked, n = _AADHAR_OR_ID_NUM_RE.subn("[ID_REDACTED]", masked)
    _bump("id", n)

    # 3. Labeled IDs (e.g., "Student ID: AB12345")
    def _replace_labeled_id(match: re.Match[str]) -> str:
        _bump("id")
        return f"{match.group(1)}: [ID_REDACTED]"

    masked = _LABELED_ID_RE.sub(_replace_labeled_id, masked)

    # 4. Emails & Phones
    masked, n = _EMAIL_RE.subn("[EMAIL_REDACTED]", masked)
    _bump("email", n)
    masked, n = _PHONE_RE.subn("[PHONE_REDACTED]", masked)
    _bump("phone", n)

    # 5. Contextual & titled person names
    def _replace_labeled_name(match: re.Match[str]) -> str:
        _bump("name")
        return f"{match.group(1)}: [NAME_REDACTED]"

    masked = _LABELED_NAME_RE.sub(_replace_labeled_name, masked)
    masked, n = _TITLE_NAME_RE.subn("[NAME_REDACTED]", masked)
    _bump("name", n)

    return masked, counts
