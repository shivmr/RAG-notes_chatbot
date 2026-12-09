"""Authenticated encryption at rest (Fernet AES-128-CBC + HMAC-SHA256)."""

import io
import json
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet, InvalidToken
import numpy as np

from config import ENCRYPTION_AT_REST, ENCRYPTION_KEY


def get_or_create_fernet(
    db_dir: Path,
    configured_key: str = ENCRYPTION_KEY,
) -> Fernet:
    """Return a Fernet cipher using ENCRYPTION_KEY or a persisted db/.master.key."""
    if configured_key:
        return Fernet(configured_key.encode("utf-8"))

    db_dir.mkdir(parents=True, exist_ok=True)
    key_file = db_dir / ".master.key"
    if key_file.exists():
        key_bytes = key_file.read_bytes().strip()
    else:
        key_bytes = Fernet.generate_key()
        key_file.write_bytes(key_bytes)
    return Fernet(key_bytes)


def write_encrypted_json(
    path: Path,
    payload: Any,
    fernet: Fernet | None,
    enabled: bool = ENCRYPTION_AT_REST,
) -> None:
    """Write JSON encrypted with Fernet when enabled, else plain UTF-8 JSON."""
    raw = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
    if enabled and fernet is not None:
        enc_path = path.with_suffix(path.suffix + ".enc")
        enc_path.write_bytes(fernet.encrypt(raw))
        path.unlink(missing_ok=True)
        return

    path.write_bytes(raw)


def read_encrypted_json(
    path: Path,
    fernet: Fernet | None,
    default: Any,
) -> Any:
    """Read encrypted (.enc) JSON if present, falling back to plain JSON for migration."""
    enc_path = path.with_suffix(path.suffix + ".enc")
    if enc_path.exists() and fernet is not None:
        try:
            plaintext = fernet.decrypt(enc_path.read_bytes())
            return json.loads(plaintext.decode("utf-8"))
        except InvalidToken as exc:
            raise RuntimeError(
                f"Failed to decrypt '{enc_path.name}'. Check ENCRYPTION_KEY or db/.master.key."
            ) from exc

    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


def write_encrypted_npy(
    path: Path,
    array: np.ndarray,
    fernet: Fernet | None,
    enabled: bool = ENCRYPTION_AT_REST,
) -> None:
    """Write a NumPy array encrypted with Fernet when enabled, else plain .npy."""
    buf = io.BytesIO()
    np.save(buf, np.asarray(array, dtype=np.float32))
    raw = buf.getvalue()

    if enabled and fernet is not None:
        enc_path = path.with_suffix(path.suffix + ".enc")
        enc_path.write_bytes(fernet.encrypt(raw))
        path.unlink(missing_ok=True)
        return

    path.write_bytes(raw)


def read_encrypted_npy(
    path: Path,
    fernet: Fernet | None,
) -> np.ndarray | None:
    """Read encrypted (.npy.enc) or plain .npy array."""
    enc_path = path.with_suffix(path.suffix + ".enc")
    if enc_path.exists() and fernet is not None:
        try:
            plaintext = fernet.decrypt(enc_path.read_bytes())
            return np.load(io.BytesIO(plaintext)).astype(np.float32, copy=False)
        except InvalidToken as exc:
            raise RuntimeError(
                f"Failed to decrypt '{enc_path.name}'. Check ENCRYPTION_KEY or db/.master.key."
            ) from exc

    if path.exists():
        return np.load(path).astype(np.float32, copy=False)
    return None
