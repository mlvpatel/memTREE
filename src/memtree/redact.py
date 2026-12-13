"""Secret redaction — scrub credentials before they are persisted OR sent to any
LLM (rules/RULES.md P5). Secrets are enforced; PII is not redacted by design —
emails and names stay, because they are legitimate memory content.
"""

from __future__ import annotations

import re
import sys
from typing import Optional

_KEY_LABEL = r"[A-Z ]*PRIVATE KEY(?: BLOCK)?"  # RSA, EC, OPENSSH, ENCRYPTED, PGP ... BLOCK
_BEGIN = rf"-----BEGIN {_KEY_LABEL}-----"
_END = rf"-----END {_KEY_LABEL}-----"
# Key body, and what sits between its lines where people paste or store a key: real or
# escaped line breaks (JSON, .env, source code), spaces, quote marks, `>` (mail and
# markdown quotes), and `+` or commas (string concatenation).
_B64 = r"[A-Za-z0-9+/=]"
_SEP_CHAR = r"[\s\"'>,+]"
_SEP = rf"(?:\\[rn]|{_SEP_CHAR})"
_BREAK = r"(?:\\[rn]|[\r\n])"
# The first separator of a run: a run is tried once, not from each of its characters.
_RUN_START = rf"(?<!{_SEP_CHAR})(?<!\\[rn])"

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # A whole key. Each header looks only as far as the next one, so a run of headers
    # with no footer stays linear.
    ("private_key", re.compile(rf"{_BEGIN}(?:(?!-----BEGIN ).)*?{_END}", re.DOTALL)),
    # A key split across two notes leaves a half with no END and one with no BEGIN,
    # in whatever format it was pasted. A header followed by key body (16 base64
    # characters past any separators, or a Proc-Type line) is masked to the end of the
    # text; a footer after key body, or starting a line, is masked from the start. A
    # header or footer only mentioned in prose is kept.
    ("private_key", re.compile(rf"{_BEGIN}{_SEP}*+(?:Proc-Type:|{_B64}{{16}}).*", re.DOTALL)),
    (
        "private_key",
        re.compile(
            rf"\A.*(?:{_B64}{{16}}{_SEP}*+(?:{_B64}{{1,15}}{_SEP}*+)?"
            rf"|{_RUN_START}(?={_SEP}*?{_BREAK}){_SEP}*+){_END}",
            re.DOTALL,
        ),
    ),
    ("api_key", re.compile(r"\bsk-(?:ant-)?[A-Za-z0-9_\-]{16,}\b")),
    ("stripe_key", re.compile(r"\bsk_(?:live|test)_[A-Za-z0-9]{8,}\b")),
    ("google_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    # header.payload.signature — a JWT carries its own credentials
    # (starts only where a token starts: from inside `eyJ-eyJ-...` each start rescanned it)
    (
        "jwt",
        re.compile(r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
    ),
    ("bearer", re.compile(r"\b([Bb]earer)\s+[A-Za-z0-9._\-]{16,}")),
    ("basic_auth", re.compile(r"\b([Bb]asic)\s+[A-Za-z0-9+/=]{16,}")),
]
# key=value / key: "value" / "key": "value" secrets. The key may carry an
# identifier prefix or suffix (AWS_SECRET_ACCESS_KEY, DB_PASSWORD, MY_APP_TOKEN,
# client_secret) — an underscore is a word character, so a plain \b missed every
# one of those. The separator group tolerates a closing quote after the key so
# JSON-style `"password": "…"` is caught too.
_KV_WORD = r"(?:password|passwd|pwd|secret|api[_-]?key|access[_-]?key|token|credentials?)"
_KV = re.compile(
    # The whole name (letters, digits, `_`, `-`), tried only where a name starts and
    # taken possessively: no position inside `a-a-a-` or `pwd-pwd-` is tried twice
    # (each used to rescan the rest of the run). A credential word must be one of its
    # parts, wherever: `__Host-token`, `DB_PASSWORD`, `x-api-key`, `--password`.
    r"(?i)(?<![A-Za-z0-9_-])"
    rf"(?=[A-Za-z0-9_-]*?(?<![A-Za-z0-9]){_KV_WORD}(?![A-Za-z0-9]))"
    r"([A-Za-z0-9_-]++)"
    r"([\"']?\s*[:=]\s*)(['\"]?)([^\s'\"]{4,})(\3)"
)
# "my password is hunter2" — prose, no separator. Requires an explicit is/was so
# "rotate the password policy" stays untouched.
_PROSE_SECRET = re.compile(
    r"(?i)\b(password|passphrase|api\s?key|secret|token)(\s+(?:is|was)\s+)(\S{6,})"
)
# scheme://user:password@host  ->  mask the password. A scheme may follow any character
# but a letter or digit (`+git+https`, `-postgres` in a diff, `Done.https`, `URL_`), in
# either case, and is at most 32 characters, so a run like `a.a.a.` stays linear.
_URL_CRED = re.compile(r"(?<![A-Za-z0-9])([A-Za-z][A-Za-z0-9+.\-]{0,31}://[^:/\s]+:)([^@/\s]+)(@)")

_MASK = "[REDACTED]"


def redact(text: str) -> tuple[str, list[str]]:
    """Return (clean_text, kinds_found). kinds_found is empty when nothing matched."""
    found: list[str] = []
    out = text

    for kind, pat in _PATTERNS:

        def repl(m: re.Match[str], _kind: str = kind) -> str:
            found.append(_kind)
            if _kind in ("bearer", "basic_auth"):
                return f"{m.group(1)} {_MASK}"  # keep the scheme, mask the credential
            return _MASK

        out = pat.sub(repl, out)

    def kv_repl(m: re.Match[str]) -> str:
        found.append("secret_kv")
        return f"{m.group(1)}{m.group(2)}{m.group(3)}{_MASK}{m.group(5)}"

    out = _KV.sub(kv_repl, out)

    def prose_repl(m: re.Match[str]) -> str:
        found.append("prose_secret")
        return f"{m.group(1)}{m.group(2)}{_MASK}"

    out = _PROSE_SECRET.sub(prose_repl, out)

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


# A predicate that names a credential outright. Anchored at the end, so facts ABOUT
# one (`password_policy`, `secret_store`) stay untouched.
_CREDENTIAL_NAME = re.compile(
    r"(?i)(?:^|[\s_-])"
    r"(?:password|passwd|pwd|passphrase|secret|api[\s_-]?key|access[\s_-]?key|token|credentials?)$"
)


def scrub_fact(subject: str, predicate: str, obj: str) -> tuple[str, str, str]:
    """Redact a fact as a whole. A secret can be harmless piece by piece and only
    show when they are read together: `db` + `password is` + the value, or a predicate
    `password` whose object is one unbroken word."""
    s, p, o = scrub(subject), scrub(predicate), scrub(obj)
    if _CREDENTIAL_NAME.search(p) and re.fullmatch(r"\S{4,}", o):
        o = _MASK
    if scrub(f"{s} {p} {o}") != f"{s} {p} {o}":
        o = _MASK
    if scrub(f"{s} {p} {o}") != f"{s} {p} {o}":
        p = _MASK
    return s, p, o


def scrub_warn(text: Optional[str], *, label: str) -> Optional[str]:
    """Redact and log when secrets were found. None stays None."""
    if text is None:
        return None
    clean, found = redact(text)
    if found:
        print(f"memTREE: redacted {len(found)} secret(s) in {label}", file=sys.stderr)
    return clean
