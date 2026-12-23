"""Secret redaction — scrub credentials before they are persisted OR sent to any
LLM (rules/RULES.md P5). Secrets are enforced; PII is not redacted by design —
emails and names stay, because they are legitimate memory content.
"""

from __future__ import annotations

import functools
import math
import re
import sys
from collections import Counter
from typing import Callable, Optional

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

_KEY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # A whole key. Each header looks only as far as the next one, so a run of headers
    # with no footer stays linear.
    ("private_key", re.compile(rf"{_BEGIN}(?:(?!-----BEGIN ).)*?{_END}", re.DOTALL)),
    # A key split across two notes leaves a half with no END and one with no BEGIN,
    # in whatever format it was pasted. A header followed by key body (16 base64
    # characters past any separators, or a Proc-Type line) is masked to the end of the
    # text; a footer after key body, or starting a line, is masked from the start. A
    # header or footer only mentioned in prose is kept.
    ("private_key", re.compile(rf"{_BEGIN}{_SEP}*+(?:Proc-Type:|{_B64}{{16}}).*", re.DOTALL)),
]
# The other half: a footer after key body, or starting a line, is masked from the start
# of the text (`_footer_half`). Only a short window before each footer is checked: the
# separators between a key's lines are a few characters, and a run of `+` (body and
# separator at once) made the old `\A.*` pattern try every position of the text.
_END_RE = re.compile(_END)
_KEY_TAIL = re.compile(
    rf"(?:{_B64}{{16}}{_SEP}{{0,64}}+(?:{_B64}{{1,15}}+{_SEP}{{0,64}}+)?"
    rf"|{_RUN_START}(?={_SEP}*?{_BREAK}){_SEP}{{0,64}}+)\Z"
)
_TAIL_REACH = 160  # the longest tail `_KEY_TAIL` matches
_FOOTERS_CHECKED = 16  # from the last: more is a crafted text, not a pasted key

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # A real key's body has a digit or a capital somewhere; `sk-learn-notes` has neither.
    # Tried only where a token starts, so `sk-sk-sk-...` is scanned once, not per `sk-`.
    (
        "api_key",
        re.compile(r"(?<![A-Za-z0-9_\-])sk-(?:ant-)?(?=[a-z_\-]*+[A-Z0-9])[A-Za-z0-9_\-]{16,}\b"),
    ),
    ("stripe_key", re.compile(r"\b[sr]k_(?:live|test)_[A-Za-z0-9]{8,}\b")),
    ("google_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("google_oauth", re.compile(r"\bya29\.[A-Za-z0-9_\-]{20,}")),
    ("aws_key", re.compile(r"\b(?:AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("gitlab_token", re.compile(r"\bgl(?:pat|dt|rt|ptt|cbt|ft|soat)-[A-Za-z0-9_\-]{20,}")),
    ("slack_token", re.compile(r"\bxox[abposre]-[A-Za-z0-9-]{10,}")),
    ("slack_token", re.compile(r"\bxapp-\d-[A-Za-z0-9-]{10,}")),
    (
        "webhook_url",
        re.compile(r"https://hooks\.slack\.com/(?:services|workflows|triggers)/[A-Za-z0-9/_\-]+"),
    ),
    (
        "webhook_url",
        re.compile(
            r"https://(?:ptb\.|canary\.)?discord(?:app)?\.com/api/webhooks/\d+/[A-Za-z0-9_\-]+"
        ),
    ),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("npm_token", re.compile(r"\bnpm_[A-Za-z0-9]{36}\b")),
    ("pypi_token", re.compile(r"\bpypi-AgE[A-Za-z0-9_\-]{50,}")),
    ("sendgrid_key", re.compile(r"\bSG\.[A-Za-z0-9_\-]{22}\.[A-Za-z0-9_\-]{43}\b")),
    ("twilio_key", re.compile(r"\bSK[0-9a-fA-F]{32}\b")),
    ("telegram_token", re.compile(r"\b\d{8,10}:AA[A-Za-z0-9_\-]{33}\b")),
    (
        "vendor_token",  # Groq, xAI, Replicate, Supabase, Linear, Shopify, DigitalOcean, Notion
        re.compile(
            r"\b(?:gsk_|xai-|r8_|sbp_|lin_api_|shp(?:at|ss|ca|pa)_|do[opr]_v1_|ntn_|whsec_)"
            r"[A-Za-z0-9]{20,}\b"
        ),
    ),
    ("notion_token", re.compile(r"\bsecret_[A-Za-z0-9]{43}\b")),
    ("sas_signature", re.compile(r"([?&]sig=)[A-Za-z0-9%+/=]{16,}")),
    # header.payload.signature — a JWT carries its own credentials
    # (starts only where a token starts: from inside `eyJ-eyJ-...` each start rescanned it)
    (
        "jwt",
        re.compile(r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
    ),
    ("bearer", re.compile(r"\b([Bb]earer)\s+[A-Za-z0-9._\-]{16,}")),
    ("basic_auth", re.compile(r"\b([Bb]asic)\s+[A-Za-z0-9+/=]{16,}")),
    # Any other scheme in an Authorization header: `Token x`, `ApiKey x`, `Digest x`.
    (
        "auth_header",
        re.compile(
            r"(?i)\b((?:proxy-)?authorization\s*:\s*)((?!bearer\b|basic\b)[A-Za-z][\w-]*)"
            r"(\s+)(?!\[REDACTED\])[^\s,;]{8,}"
        ),
    ),
]
# key=value / key: "value" / "key": "value" secrets. The key may carry an
# identifier prefix or suffix (AWS_SECRET_ACCESS_KEY, DB_PASSWORD, MY_APP_TOKEN,
# client_secret) — an underscore is a word character, so a plain \b missed every
# one of those. The separator group tolerates a closing quote after the key so
# JSON-style `"password": "…"` is caught too.
_KV_WORD = (
    r"(?:password|passwd|passphrase|pass|pwd|pw|secret|api[_-]?key|access[_-]?key"
    r"|(?:private|encryption|signing|master|account|app)[_-]?key|token|credentials?)"
)
_KV = re.compile(
    # The whole name (letters, digits, `_`, `-`), tried only where a name starts and
    # taken possessively: no position inside `a-a-a-` or `pwd-pwd-` is tried twice
    # (each used to rescan the rest of the run). A credential word must be one of its
    # parts, wherever: `__Host-token`, `DB_PASSWORD`, `x-api-key`, `--password`.
    r"(?i)(?<![A-Za-z0-9_-])"
    rf"(?=[A-Za-z0-9_-]*?(?<![A-Za-z0-9]){_KV_WORD}(?![A-Za-z0-9]))"
    r"([A-Za-z0-9_-]++)"
    # A quoted value may hold spaces (`PASSWORD="correct horse"`); a bare one ends at one.
    r"([\"']?\s*[:=]\s*)(?:(['\"])([^'\"\r\n]{4,}+)\3|([^\s'\"]{4,}))"
)
_KV_PART = re.compile(rf"(?i)(?<![A-Za-z0-9]){_KV_WORD}(?![A-Za-z0-9])")
# A credential name, written as an identifier, then a space and a token: `VERCEL_TOKEN x`,
# `X-Api-Key x`. The token must hold a digit and a letter, so prose stays untouched.
_LABELLED = re.compile(
    r"(?i)(?<![A-Za-z0-9_-])"
    rf"((?=[A-Za-z0-9_-]*?(?<![A-Za-z0-9]){_KV_WORD}(?![A-Za-z0-9]))"
    r"[A-Za-z0-9]++(?:[_-][A-Za-z0-9]++)++)"
    r"([ \t]+)(?=[^\s]*\d)(?=[^\s]*[A-Za-z])[A-Za-z0-9+/=_.\-]{16,}+(?!\S)"
)
# Credentials on a command line: `curl -u user:pass`, `--password pass`, `mysql -ppass`.
_CLI_USER = re.compile(r"(?<![A-Za-z0-9-])((?:-u|--user)\s+[^\s:@]+:)([^\s@]+)")
_CLI_PASSWORD = re.compile(r"(?<![A-Za-z0-9-])(--(?:password|passwd|pass)\s+)(?!-)\S+")
_MYSQL_P = re.compile(r"\b((?:mysql|mysqldump|mysqladmin|mariadb)\b[^\r\n]{0,200}?\s-p)[^\s-]\S*")
# Every value in a Cookie or Set-Cookie header: a session id carries no credential word.
_COOKIE = re.compile(r"(?i)\b((?:set-)?cookie\s*:\s*)([^\r\n]+)")
_COOKIE_VALUE = re.compile(r"(=)([^;\s]+)")
# "my password is hunter2", "the password for prod is hunter2" — prose, no separator.
# Requires an explicit is/was so "rotate the password policy" stays untouched.
_PROSE_SECRET = re.compile(
    r"(?i)\b(password|passphrase|api\s?key|secret|token)"
    r"((?:\s+for\s+[\w.\-]{1,64})?\s+(?:is|was)\s+)(\S{6,})"
)
# An unlabelled token that reads as random: a pasted cloud secret has no name beside it.
_TOKEN_RUN = re.compile(r"(?<![A-Za-z0-9+/_\-])[A-Za-z0-9+/_\-]{32,}+={0,2}(?![A-Za-z0-9+/=_\-])")
_WORD_RUN = re.compile(r"[a-z]{4,}")
_HEXISH = re.compile(r"[0-9a-fA-F\-]+")
# scheme://user:password@host  ->  mask the password. A scheme may follow any character
# but a letter or digit (`+git+https`, `-postgres` in a diff, `Done.https`, `URL_`), in
# either case, and is at most 32 characters, so a run like `a.a.a.` stays linear.
_URL_CRED = re.compile(r"(?<![A-Za-z0-9])([A-Za-z][A-Za-z0-9+.\-]{0,31}://[^:/\s]+:)([^@/\s]+)(@)")

_MASK = "[REDACTED]"


def _vendor(kind: str, m: re.Match[str]) -> Optional[str]:
    if kind in ("bearer", "basic_auth"):
        return f"{m.group(1)} {_MASK}"  # keep the scheme, mask the credential
    if kind == "auth_header":
        return f"{m.group(1)}{m.group(2)}{m.group(3)}{_MASK}"
    if kind == "sas_signature":
        return f"{m.group(1)}{_MASK}"
    return _MASK


def _kv(m: re.Match[str]) -> Optional[str]:
    name, sep, quote, quoted, bare = m.group(1, 2, 3, 4, 5)
    value = quoted if quote else bare
    if value.isdigit() and {p.lower() for p in _KV_PART.findall(name)} == {"token"}:
        return None  # `token=4096` counts tokens; a numeric secret has another name
    q = quote or ""
    return f"{name}{sep}{q}{_MASK}{q}"


def _looks_random(token: str) -> Optional[str]:
    """Mask a token that reads as random. Calibrated on random keys (97-100% of 32-86
    characters caught) against identifiers, paths and model names (none caught):
    a run of four lowercase letters is a word, and real names are mostly words. A hex
    string is kept, as a digest or a UUID is not a key (decision 26)."""
    body = token.rstrip("=")
    if _HEXISH.fullmatch(body):
        return None
    if not (
        any(c.isdigit() for c in body)
        and any(c.isupper() for c in body)
        and any(c.islower() for c in body)
    ):
        return None
    words = sum(len(w) for w in _WORD_RUN.findall(body)) / len(body)
    if words >= (0.25 if body.count("/") >= 2 else 0.35):
        return None
    n = len(body)
    entropy = -sum(c / n * math.log2(c / n) for c in Counter(body).values())
    return _MASK if entropy >= 4.2 else None


# After the vendor formats, in order; each returns the replacement, or None to keep it.
_RULES: list[tuple[re.Pattern[str], str, Callable[[re.Match[str]], Optional[str]]]] = [
    (_KV, "secret_kv", _kv),
    (_LABELLED, "secret_kv", lambda m: f"{m.group(1)}{m.group(2)}{_MASK}"),
    (_CLI_USER, "cli_credential", lambda m: None if m[2].isdigit() else f"{m[1]}{_MASK}"),
    (_CLI_PASSWORD, "cli_credential", lambda m: f"{m.group(1)}{_MASK}"),
    (_MYSQL_P, "cli_credential", lambda m: f"{m.group(1)}{_MASK}"),
    (
        _COOKIE,
        "cookie",
        lambda m: m.group(1) + _COOKIE_VALUE.sub(lambda v: f"{v.group(1)}{_MASK}", m.group(2)),
    ),
    (_PROSE_SECRET, "prose_secret", lambda m: f"{m.group(1)}{m.group(2)}{_MASK}"),
    (_URL_CRED, "url_credential", lambda m: f"{m.group(1)}{_MASK}{m.group(3)}"),
    (_TOKEN_RUN, "high_entropy", lambda m: _looks_random(m.group(0))),
]


def _footer_half(text: str) -> Optional[int]:
    """Where a key's second half ends: the last footer that follows key body or starts a
    line, as a key split across two notes leaves it. None when there is none."""
    footers = list(_END_RE.finditer(text))[-_FOOTERS_CHECKED:]
    for m in reversed(footers):
        if _KEY_TAIL.search(text, max(0, m.start() - _TAIL_REACH), m.start()):
            return m.end()
    return None


def redact(text: str) -> tuple[str, list[str]]:
    """Return (clean_text, kinds_found). kinds_found is empty when nothing matched."""
    found: list[str] = []

    def apply(pat: re.Pattern[str], kind: str, fn: Callable[[re.Match[str]], Optional[str]]):
        def repl(m: re.Match[str]) -> str:
            new = fn(m)
            if new is None:
                return m.group(0)
            found.append(kind)
            return new

        return pat.sub(repl, out)

    out = text
    for kind, pat in _KEY_PATTERNS:
        out = apply(pat, kind, functools.partial(_vendor, kind))
    end = _footer_half(out)
    if end is not None:
        found.append("private_key")
        out = _MASK + out[end:]
    for kind, pat in _PATTERNS:
        out = apply(pat, kind, functools.partial(_vendor, kind))
    for pat, kind, fn in _RULES:
        out = apply(pat, kind, fn)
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
