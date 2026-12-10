
import re
from typing import Any


# Patterns for personally identifiable information (PII)
PII_PATTERNS = [
    (
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[EMAIL]",
    ),
    (
        re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\d[-.\s]?){10}\b"),
        "[PHONE]",
    ),
    (
        re.compile(
            r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
            r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b"
        ),
        "[IP_ADDRESS]",
    ),
]

# Credential patterns: redact the value, not the entire ticket.
SECRET_PATTERNS = [
    re.compile(
        r"""(?i)\b(password|passwd|pwd|api[_-]?key|secret[_-]?key|"""
        r"""access[_-]?token|auth[_-]?token|client[_-]?secret)"""
        r"""(\s*[:=]\s*)["']?([^\s,;"']+)"""
    ),
    re.compile(
        r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+"
    ),
]


def redact_text(text: str) -> str:
    """Redact PII and credentials from a text string."""
    if not isinstance(text, str):
        raise TypeError("redact_text expects a string")

    redacted = text

    # Mask credentials first so their values are not processed separately.
    redacted = SECRET_PATTERNS[0].sub(
        lambda match: f"{match.group(1)}{match.group(2)}[REDACTED]",
        redacted,
    )
    redacted = SECRET_PATTERNS[1].sub("Bearer [REDACTED]", redacted)

    for pattern, replacement in PII_PATTERNS:
        redacted = pattern.sub(replacement, redacted)

    return redacted



def redact_ticket(ticket: dict[str, Any]) -> dict[str, Any]:
    """
    Return a redacted copy of a ticket.
    Recursively processes dictionaries, lists and strings.
    Masks values of sensitive dictionary keys.
    Does not modify the original ticket.
    """

    sensitive_keys = {
        "password", "passwd", "pwd",
        "api_key", "api-key", "apikey",
        "secret", "secret_key", "client_secret",
        "access_token", "auth_token", "token",
        "authorization", "credentials",
    }

    def redact_value(value: Any, key: str = "") -> Any:
        if key.lower() in sensitive_keys:
            return "[REDACTED]"

        if isinstance(value, str):
            return redact_text(value)

        if isinstance(value, dict):
            return {
                k: redact_value(v, str(k))
                for k, v in value.items()
            }

        if isinstance(value, list):
            return [redact_value(item) for item in value]

        return value

    return redact_value(ticket)
