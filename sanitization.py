"""Redact common credential formats from developer-provided text."""

import re


_BEARER_TOKEN = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*")
_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")
_LABELED_SECRET = re.compile(
    r"""(?ix)
    (?P<label>\b(?:access[_ -]?token|refresh[_ -]?token|client[_ -]?secret|
        api[_ -]?key|password|secret|authorization)\b["']?\s*[:=]\s*)
    (?P<quote>["']?)
    [^\s,;"']+
    (?P=quote)
    """
)


def redact_sensitive_data(text: str) -> str:
    """Redact bearer tokens, JWTs, and values labeled as credentials."""
    redacted = _BEARER_TOKEN.sub("Bearer [REDACTED]", text)
    redacted = _JWT.sub("[REDACTED_JWT]", redacted)

    def replace_labeled_secret(match: re.Match[str]) -> str:
        quote = match.group("quote")
        return f"{match.group('label')}{quote}[REDACTED]{quote}"

    return _LABELED_SECRET.sub(replace_labeled_secret, redacted)
