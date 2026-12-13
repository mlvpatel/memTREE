"""Secret formats that must never be persisted (rule P5).

Every value here is invented. The formats come from probing the redactor: 7 of
these 8 families used to pass through untouched, and once a secret is stored
there is no way to remove it, so the redactor is the only line of defence.

PII is deliberately NOT redacted — names, emails and places are legitimate
memory content — so the false-positive cases below matter as much as the hits.
"""

import random
import string
import time

import pytest

from memtree.redact import redact

LEAKED = [
    ("aws_env_key", "AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEX", "wJalrXUtnFEMI"),
    ("db_password_env", "DB_PASSWORD=hunter2hunter2", "hunter2hunter2"),
    ("prefixed_token_env", "MY_APP_TOKEN=abcd1234efgh5678", "abcd1234efgh5678"),
    ("client_secret_json", '{"client_secret": "abcd1234efgh5678"}', "abcd1234efgh5678"),
    (
        "jwt",
        "eyJhbGciOiJIUzI1NiJ9" + ".eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9P",
        "dozjgNryP4J3jVmNHl0w5N_XgL0n3I9P",
    ),
    ("hf_token", "hf" + "_AbCdEfGhIjKlMnOpQrStUvWxYz012345", "AbCdEfGhIjKlMnOpQrStUvWxYz012345"),
    ("prose_password", "my password is hunter2hunter2", "hunter2hunter2"),
    ("basic_auth", "Authorization: Basic dXNlcjpwYXNzd29yZDEyMzQ=", "dXNlcjpwYXNzd29yZDEyMzQ="),
    ("openai_key", "sk-" + "proj-abcdefghijklmnopqrstuvwxyz0123", "abcdefghijklmnopqrstuvwxyz0123"),
    ("bearer", "Bearer aaaabbbbccccddddeeeeffffgggghhhh", "aaaabbbbccccddddeeeeffffgggghhhh"),
    ("url_credentials", "postgres://user:s3cr3tpass@localhost/db", "s3cr3tpass"),
    ("aws_access_id", "AKIA" + "IOSFODNN7EXAMPLE leaked", "AKIA" + "IOSFODNN7EXAMPLE"),
]

KEPT = [
    ("ordinary_names", "Dana in Berlin emailed me about the roadmap"),
    ("email", "reach me at malav@example.com about the release"),
    ("commit_sha", "the fix landed in commit 9a812c4f8e1b2d3a4c5e6f70819a2b3c4d5e6f70"),
    ("uuid", "memory id 3f9a2c1e-7b4d-4c8a-9e2f-1a2b3c4d5e6f was superseded"),
    ("prose_about_passwords", "we should rotate the password policy next quarter"),
    ("code_reference", 'the handler reads request.headers["authorization"] first'),
]


@pytest.mark.parametrize("label,text,secret", LEAKED, ids=[c[0] for c in LEAKED])
def test_secret_is_redacted(label, text, secret):
    clean, found = redact(text)
    assert secret not in clean, f"{label}: secret survived as {clean!r}"
    assert found, f"{label}: redaction reported nothing"
    assert "[REDACTED]" in clean


@pytest.mark.parametrize("label,text", KEPT, ids=[c[0] for c in KEPT])
def test_legitimate_content_is_untouched(label, text):
    clean, found = redact(text)
    assert clean == text, f"{label}: text was altered to {clean!r}"
    assert found == []


def test_key_name_survives_so_the_memory_still_makes_sense():
    """Mask the value, keep the key: a memory that says a token was rotated is
    still useful, and the citation stays readable."""
    clean, found = redact("set GITHUB_TOKEN=gh" + "p_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789 in CI")
    assert "GITHUB_TOKEN" in clean and "gh" + "p_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789" not in clean
    assert found


def _private_key() -> tuple[str, list[str]]:
    rng = random.Random(7)  # an invented key: 40 base64 lines
    abc = string.ascii_letters + string.digits + "+/"
    lines = ["".join(rng.choice(abc) for _ in range(64)) for _ in range(40)]
    body = "\n".join(lines)
    return "-----BEGIN RSA " + f"PRIVATE KEY-----\n{body}\n-----END RSA PRIVATE KEY-----", lines


KEY_FORMATS = {  # how a key's lines are joined where people paste or store it
    "lf": lambda lines: "\n".join(lines),
    "crlf": lambda lines: "\r\n".join(lines),
    "cr": lambda lines: "\r".join(lines),
    "spaces": lambda lines: " ".join(lines),
    "json": lambda lines: '{"private_key": "' + "\\n".join(lines) + '\\n"}',
    "env": lambda lines: 'KEY="' + "\\n".join(lines) + '"',
    "python": lambda lines: '"' + '\\n"\n"'.join(lines) + '\\n"',
    "quoted": lambda lines: "> " + "\n> ".join(lines),
    "yaml": lambda lines: "key: |\n  " + "\n  ".join(lines),
}


@pytest.mark.parametrize("fmt", KEY_FORMATS)
def test_no_cut_of_a_private_key_leaks_its_body(fmt):
    """A key split across two notes (as the size limit's "split it" advice can do) was
    stored in the clear; then only a key with real line breaks was caught, so one split
    inside a JSON string, an .env value or a quote kept its body at almost every cut."""
    rng = random.Random(11)  # an invented key: five full lines and a short last one
    abc = string.ascii_letters + string.digits + "+/"
    body = ["".join(rng.choice(abc) for _ in range(64)) for _ in range(5)] + ["AbC="]
    key = KEY_FORMATS[fmt](
        ["-----BEGIN RSA " + "PRIVATE KEY-----", *body, "-----END RSA PRIVATE KEY-----"]
    )
    pieces = {line[i : i + 16] for line in body for i in range(len(line) - 15)}
    for cut in range(len(key) + 1):
        first, _ = redact(f"note one: {key[:cut]}")
        second, _ = redact(f"{key[cut:]} note two")
        for half in (first, second):
            leaked = [half[i : i + 16] for i in range(len(half) - 15) if half[i : i + 16] in pieces]
            assert not leaked, (cut, leaked[:1])
        assert first.startswith("note one: ") and second.endswith(" note two")


S = "hunter22secretX"
H, P = "https" + "://", "postgres" + "://"
MASKED = [  # secrets each redactor change must keep masking, whatever comes before them
    f"db-password={S}",
    f"my-app-token: {S}",
    f"x-auth-token={S}",
    f"--api-key={S}",
    f"-pwd={S}",
    f"foo--password={S}",
    f'{{"db-password": "{S}"}}',
    f"export DB_PASSWORD={S}",
    f"Cookie: __Host-token={S}",
    f"Set-Cookie: __Secure-session-token={S}; Path=/",
    f"_db-password={S}",
    f"x__db-password={S}",
    f"$_db-token={S}",
    f"__Host-api-key: {S}",
    f"_auth-token: {S}",
    f"__Secure-next-auth.session-token={S}",
    f"git+{H}u:{S}@h",
    f"see:{H}u:{S}@h",
    f"({H}u:{S}@h)",
    f".{H}u:{S}@h",
    f"-{H}u:{S}@h",
    f"_{H}u:{S}@h",
    f"Done.{H}u:{S}@h",
    f"1.{H}u:{S}@h",
    f"+git+{H}oauth2:{S}@h/g/r.git",
    f"-{P}admin:{S}@db/x",
    f"+{P}admin:{S}@db/x",
    f"PROD-{P}admin:{S}@db",
    f"URL_{P}admin:{S}@db",
    f"{H.upper()}u:{S}@h",
]


@pytest.mark.parametrize("text", MASKED)
def test_a_secret_after_any_separator_is_redacted(text):
    """Making two patterns linear stopped them matching after `_`, `-`, `+` or `.`: cookie
    names like `__Host-token=` and diff lines adding a credentialed URL were stored."""
    assert S not in redact(text)[0]


@pytest.mark.parametrize(
    "text",
    [
        "Ops runbook: the key file must begin with -----BEGIN OPENSSH " + "PRIVATE KEY----- "
        "or ssh refuses it. Rotate every 90 days; owner is the platform team.",
        "Check the file ends with -----END RSA PRIVATE KEY-----. Standup is at 10.",
    ],
    ids=["header", "footer"],
)
def test_a_mention_of_a_key_header_or_footer_is_kept(text):
    """Masking a key's half to the end or from the start of the text erased notes that
    only mention the header or footer. A key file puts each on its own line."""
    assert redact(text) == (text, [])


def test_a_pgp_private_key_is_redacted():
    pem, lines = _private_key()
    pgp = pem.replace("RSA PRIVATE KEY", "PGP PRIVATE KEY BLOCK")
    clean, _ = redact(f"backup key:\n{pgp}\nkeep it offline")
    assert not any(line[8:56] in clean for line in lines) and clean.endswith("keep it offline")


@pytest.mark.parametrize(
    "run",
    [
        "a-",
        "a.",
        "de-",
        "a:",
        "pwd-",
        "token_",
        "eyJ-",
        "-----BEGIN RSA " + "PRIVATE KEY----- ",
        "\\n",  # escaped line breaks, as in JSON
        "\n",
        " \n",
    ],
)
def test_redaction_stays_linear_on_separator_runs(run):
    """A match could start after every hyphen or dot, or rescan a run that repeats a
    credential word or a key header: 160k characters took minutes, and the server
    waits for each call."""
    started = time.perf_counter()
    redact(run * (160_000 // len(run)))
    assert time.perf_counter() - started < 1.0


@pytest.mark.parametrize(
    "text, secret",
    [("--password=hunter22", "hunter22"), ("x-api-key: abcd1234efgh", "abcd1234efgh")],
)
def test_hyphenated_secret_names_are_still_redacted(text, secret):
    assert secret not in redact(text)[0]
