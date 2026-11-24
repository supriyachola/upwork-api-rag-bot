from sanitization import redact_sensitive_data


def test_redacts_labeled_secrets_and_bearer_tokens():
    text = (
        "access_token=abc123 client_secret: 'private-value' "
        "Authorization: Bearer eyJhbGciOi.test.signature"
    )

    redacted = redact_sensitive_data(text)

    assert "abc123" not in redacted
    assert "private-value" not in redacted
    assert "Bearer eyJ" not in redacted
    assert "[REDACTED]" in redacted


def test_preserves_non_secret_text_and_unlabeled_identifiers():
    text = "The endpoint is /v2/users and returns HTTP 401."

    assert redact_sensitive_data(text) == text


def test_redacts_json_quoted_secret_values():
    redacted = redact_sensitive_data('{"client_secret": "top-secret"}')

    assert "top-secret" not in redacted
    assert "[REDACTED]" in redacted
