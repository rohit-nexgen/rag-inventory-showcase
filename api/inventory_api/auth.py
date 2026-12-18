"""API-key authentication via the X-API-Key header."""

from __future__ import annotations

import hashlib
import hmac

from fastapi import Request, Security
from fastapi.security import APIKeyHeader

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

from .errors import ApiError


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def key_is_valid(candidate: str, valid_keys: set[str]) -> bool:
    ok = False
    for k in valid_keys:
        # compare all keys so timing does not reveal which key matched
        if hmac.compare_digest(candidate.encode("utf-8"), k.encode("utf-8")):
            ok = True
    return ok


async def require_api_key(request: Request, _key: str | None = Security(api_key_header)) -> str:
    """Dependency: returns a stable identifier for the authenticated key."""
    settings = request.app.state.settings
    provided = request.headers.get("X-API-Key")
    if not provided:
        raise ApiError(401, "unauthorized", "Missing API key. Send it in the X-API-Key header.",
                       headers={"WWW-Authenticate": "ApiKey"})
    if not settings.api_keys:
        raise ApiError(401, "unauthorized",
                       "No API keys are configured on the server.",
                       headers={"WWW-Authenticate": "ApiKey"})
    if not key_is_valid(provided, settings.api_keys):
        raise ApiError(401, "unauthorized", "Invalid API key.", headers={"WWW-Authenticate": "ApiKey"})
    ident = "key:" + hash_key(provided)
    request.state.rate_identity = ident
    return ident
