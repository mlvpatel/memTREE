"""Secret redaction — scrub credentials before they are persisted OR sent to any
LLM (rules/RULES.md P5). Secrets are enforced; PII is not redacted by design —
emails and names stay, because they are legitimate memory content.
"""

from __future__ import annotations

import re
import sys
from typing import Optional

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "private_key",
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL
        ),
    ),
    ("api_key", re.compile(r"\bsk-(?:ant-)?[A-Za-z0-9_\-]{16,}\b")),
    ("stripe_key", re.compile(r"\bsk_(?:live|test)_[A-Za-z0-9]{8,}\b")),
    ("google_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("bearer", re.compile(r"\b([Bb]earer)\s+[A-Za-z0-9._\-]{16,}")),
]
# key=value / key: "value" / "key": "value" secrets. The separator group tolerates
# a closing quote after the key so JSON-style `"password": "…"` is caught, not just
# bare `password=…`.
_KV = re.compile(
    r"(?i)\b(password|passwd|pwd|secret|api[_-]?key|access[_-]?key|token)([\"']?\s*[:=]\s*)(['\"]?)([^\s'\"]{4,})(\3)"
)
# scheme://user:password@host  ->  mask the password
_URL_CRED = re.compile(r"\b([a-z][a-z0-9+.\-]*://[^:/\s]+:)([^@/\s]+)(@)")

_MASK = "[REDACTED]"


def redact(text: str) -> tuple[str, list[str]]:
    """Return (clean_text, kinds_found). kinds_found is empty when nothing matched."""
    found: list[str] = []
    out = text

    for kind, pat in _PATTERNS:

        def repl(m: re.Match[str], _kind: str = kind) -> str:
            found.append(_kind)
            if _kind == "bearer":
                return f"{m.group(1)} {_MASK}"
            return _MASK

        out = pat.sub(repl, out)

    def kv_repl(m: re.Match[str]) -> str:
        found.append("secret_kv")
        return f"{m.group(1)}{m.group(2)}{m.group(3)}{_MASK}{m.group(5)}"

    out = _KV.sub(kv_repl, out)

    def url_repl(m: re.Match[str]) -> str:
        found.append("url_credential")
        return f"{m.group(1)}{_MASK}{m.group(3)}"

    out = _URL_CRED.sub(url_repl, out)

    return out, list(dict.fromkeys(found))


def scrub(text: Optional[str]) -> str:
    """Return redacted text (or empty string for None)."""
    if not text:
        return "" if text is None else text
    return redact(text)[0]


def scrub_warn(text: Optional[str], *, label: str) -> Optional[str]:
    """Redact and log when secrets were found. None stays None."""
    if text is None:
        return None
    clean, found = redact(text)
    if found:
        print(f"memTREE: redacted {len(found)} secret(s) in {label}", file=sys.stderr)
    return clean
