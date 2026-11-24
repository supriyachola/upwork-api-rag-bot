"""Authentication dependency for the public API routes."""

import hmac
import os

from fastapi import Header, HTTPException


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    expected_key = os.getenv("API_ACCESS_TOKEN")
    if not expected_key:
        raise HTTPException(
            status_code=503,
            detail="API authentication is not configured.",
        )
    if not x_api_key or not hmac.compare_digest(x_api_key, expected_key):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")
