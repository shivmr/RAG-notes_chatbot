"""Centralized configuration loaded from .env and environment variables."""

import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
BACKEND_DIR: Path = Path(__file__).resolve().parent


def _detect_env_encoding(path: Path) -> str:
    """Detect BOM-based encoding so PowerShell UTF-8/UTF-16 .env files load cleanly."""
    if path.exists():
        prefix = path.read_bytes()[:2]
        if prefix in (b"\xff\xfe", b"\xfe\xff"):
            return "utf-16"
    return "utf-8-sig"


def load_project_env(env_path: Path | None = None) -> None:
    """Load environment variables from explicit env_path or project .env."""
    if env_path is not None:
        load_dotenv(
            dotenv_path=env_path,
            override=True,
            encoding=_detect_env_encoding(env_path),
        )
        return

    for candidate in (PROJECT_ROOT / ".env", BACKEND_DIR / ".env"):
        if candidate.exists():
            should_override = not os.getenv("GEMINI_API_KEY", "").strip()
            load_dotenv(
                dotenv_path=candidate,
                override=should_override,
                encoding=_detect_env_encoding(candidate),
            )
    load_dotenv(override=False, encoding="utf-8-sig")


load_project_env()


def _parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


NOTES_DIR: Path = Path(os.getenv("NOTES_DIR", str(PROJECT_ROOT / "notes")))
DB_DIR: Path = Path(os.getenv("DB_DIR", str(PROJECT_ROOT / "db")))

API_HOST: str = os.getenv("API_HOST", "127.0.0.1")
API_PORT: int = int(os.getenv("API_PORT", "8000"))
CORS_ORIGINS: list[str] = _parse_csv(
    os.getenv("CORS_ORIGINS", "http://127.0.0.1:5173,http://localhost:5173")
)

EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
GENERATION_MODEL: str = os.getenv("GENERATION_MODEL", "gemini-3.5-flash-lite")

CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "600"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "90"))
DEFAULT_TOP_K: int = int(os.getenv("TOP_K", "5"))
DEFAULT_MIN_SCORE: float = float(os.getenv("MIN_SCORE", "0.45"))
BATCH_SIZE: int = int(os.getenv("EMBED_BATCH_SIZE", "50"))
