"""Runtime configuration, read from environment variables.

API keys are never stored in the repository. They come from either the
`RAG_API_KEYS` environment variable (comma-separated) or a key file that lives
outside the repository (default: ~/.config/rag-inventory-showcase/api_keys).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_KEY_FILE = Path.home() / ".config" / "rag-inventory-showcase" / "api_keys"


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


@dataclass
class Settings:
    api_keys: set[str] = field(default_factory=set)
    key_file: Path = DEFAULT_KEY_FILE
    # Per authenticated key.
    rate_limit_requests: int = 60
    # Per client IP on unauthenticated routes (health, docs, failed auth).
    rate_limit_anon_requests: int = 30
    rate_limit_window_seconds: int = 60
    max_upload_bytes: int = 5 * 1024 * 1024
    inventory_data_path: str | None = None
    enable_fallback: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        key_file = Path(os.environ.get("RAG_API_KEYS_FILE", str(DEFAULT_KEY_FILE))).expanduser()
        keys: set[str] = set()
        env_keys = os.environ.get("RAG_API_KEYS", "")
        keys.update(k.strip() for k in env_keys.split(",") if k.strip())
        if key_file.is_file():
            for line in key_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    keys.add(line)
        return cls(
            api_keys=keys,
            key_file=key_file,
            rate_limit_requests=_int("RAG_RATE_LIMIT_REQUESTS", 60),
            rate_limit_anon_requests=_int("RAG_RATE_LIMIT_ANON_REQUESTS", 30),
            rate_limit_window_seconds=_int("RAG_RATE_LIMIT_WINDOW_SECONDS", 60),
            max_upload_bytes=_int("RAG_MAX_UPLOAD_BYTES", 5 * 1024 * 1024),
            inventory_data_path=os.environ.get("RAG_INVENTORY_DATA") or None,
            enable_fallback=os.environ.get("RAG_DISABLE_FALLBACK", "").lower() not in {"1", "true", "yes"},
        )
