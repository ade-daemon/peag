"""
API-key authentication for the PEAG gateway.

Every request must carry one of the keys listed in PEAG_API_KEYS
(comma-separated), either as:

    Authorization: Bearer <key>     (OpenAI clients, Open WebUI, curl)
    x-api-key: <key>                (Anthropic clients, e.g. Claude Code)

Exempt paths: /health (k8s probes), /metrics (Prometheus scrape),
and the API docs (/docs, /openapi.json), which expose no data.

If PEAG_API_KEYS is empty the gateway fails closed and rejects every
request, unless PEAG_AUTH_DISABLED=true is set explicitly (local dev only).
"""

import hmac
import logging
import os

from fastapi import Request
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)

API_KEYS = [k.strip() for k in os.getenv("PEAG_API_KEYS", "").split(",") if k.strip()]
AUTH_DISABLED = os.getenv("PEAG_AUTH_DISABLED", "").lower() == "true"

EXEMPT_EXACT = {"/health", "/docs", "/docs/oauth2-redirect", "/openapi.json"}
EXEMPT_PREFIXES = ("/metrics",)

if AUTH_DISABLED:
    logger.warning("PEAG_AUTH_DISABLED=true: the gateway accepts unauthenticated requests")
elif not API_KEYS:
    logger.error("PEAG_API_KEYS is empty: every request will be rejected until keys are configured")
else:
    logger.info(f"API-key auth enabled ({len(API_KEYS)} key(s) configured)")


def _extract_key(request: Request) -> str | None:
    auth = request.headers.get("authorization", "")
    if auth[:7].lower() == "bearer ":
        return auth[7:].strip()
    return request.headers.get("x-api-key")


def _key_is_valid(presented: str) -> bool:
    # Compare against every key in constant time, without short-circuiting.
    ok = False
    for key in API_KEYS:
        ok |= hmac.compare_digest(presented.encode(), key.encode())
    return ok


def _is_exempt(request: Request) -> bool:
    path = request.url.path
    return (
        request.method == "OPTIONS"  # CORS preflight carries no credentials
        or path in EXEMPT_EXACT
        or path.startswith(EXEMPT_PREFIXES)
    )


async def require_api_key(request: Request, call_next):
    if AUTH_DISABLED or _is_exempt(request):
        return await call_next(request)

    if not API_KEYS:
        return JSONResponse(
            {"detail": "Gateway auth is not configured (PEAG_API_KEYS is empty)."},
            status_code=503,
        )

    presented = _extract_key(request)
    if not presented or not _key_is_valid(presented):
        return JSONResponse(
            {"detail": "Missing or invalid API key."},
            status_code=401,
            headers={"WWW-Authenticate": "Bearer"},
        )

    return await call_next(request)
