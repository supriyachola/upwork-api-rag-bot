import pytest
from fastapi import HTTPException

from api_auth import require_api_key


def test_api_auth_fails_closed_when_token_is_not_configured(monkeypatch):
    monkeypatch.delenv("API_ACCESS_TOKEN", raising=False)

    with pytest.raises(HTTPException) as exc_info:
        require_api_key("provided-token")

    assert exc_info.value.status_code == 503


@pytest.mark.parametrize("provided_key", [None, "wrong-token"])
def test_api_auth_rejects_missing_or_incorrect_token(monkeypatch, provided_key):
    monkeypatch.setenv("API_ACCESS_TOKEN", "expected-token")

    with pytest.raises(HTTPException) as exc_info:
        require_api_key(provided_key)

    assert exc_info.value.status_code == 401


def test_api_auth_accepts_configured_token(monkeypatch):
    monkeypatch.setenv("API_ACCESS_TOKEN", "expected-token")

    assert require_api_key("expected-token") is None
