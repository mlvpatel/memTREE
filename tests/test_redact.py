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


# --- decision 26: the corpus the redactor must mask -------------------------------
# Every value is generated here from a fixed seed, and each vendor prefix is split, so
# no token-shaped text sits in the source. A probe of these formats found 36 of 43
# kept; the one still kept on purpose (a bare hex digest) is under CORPUS_KEPT.
_rng = random.Random(20261222)
_ALNUM = string.ascii_letters + string.digits
_B64 = _ALNUM + "+/"
_HEX = "0123456789abcdef"


def _r(n: int, alphabet: str = _ALNUM) -> str:
    return "".join(_rng.choice(alphabet) for _ in range(n))


def _corpus() -> dict[str, tuple[str, str]]:
    """Each format as (text, the part that must not survive)."""
    c = {}
    s = _r(16, string.ascii_uppercase + string.digits)
    c["aws_sts_key"] = ("ASI" + "A" + s, s)
    s = _r(40, _B64)
    c["aws_secret_spaced"] = (f"aws_secret_access_key = {s}", s)
    s = _r(20)
    c["gitlab_token"] = ("gl" + "pat-" + s, s)
    s = _r(36)
    c["npm_token"] = ("np" + "m_" + s, s)
    s = _r(60)
    c["pypi_token"] = ("py" + "pi-AgEIcHlwaS5vcmc" + s, s)
    s = _r(43)
    c["sendgrid_key"] = ("S" + "G." + _r(22) + "." + s, s)
    s = _r(32, _HEX)
    c["twilio_key"] = ("S" + "K" + s, s)
    s = _r(24)
    hooks = "https://hooks." + "sl" + "ack.com/services/T"
    c["slack_webhook"] = (f"{hooks}{_r(8, string.ascii_uppercase)}/B{_r(8, 'ABCDEFGH')}/{s}", s)
    s = _r(68)
    discord = "https://disc" + "ord.com/api/webhooks/"
    c["discord_webhook"] = (discord + _r(18, "0123456789") + "/" + s, s)
    s = _r(33)
    c["telegram_token"] = (_r(10, "123456789") + ":AA" + s, s)
    s = _r(60)
    c["google_oauth"] = ("ya" + "29." + s, s)
    s = _r(86, _B64)
    c["azure_storage"] = (
        f"DefaultEndpointsProtocol=https;AccountName=acct;AccountKey={s}==;EndpointSuffix=x",
        s,
    )
    s = _r(43, _B64)
    c["azure_sas"] = (f"https://acct.blob.example/c?sv=2022&sig={s}%3D", s)
    for name, prefix, n, alphabet in [
        ("groq", "gs" + "k_", 52, _ALNUM),
        ("xai", "xa" + "i-", 80, _ALNUM),
        ("replicate", "r" + "8_", 37, _ALNUM),
        ("digitalocean", "do" + "p_v1_", 64, _HEX),
        ("supabase", "sb" + "p_", 40, _HEX),
        ("linear", "lin" + "_api_", 40, _ALNUM),
        ("notion", "sec" + "ret_", 43, _ALNUM),
        ("stripe_restricted", "rk" + "_live_", 24, _ALNUM),
        ("stripe_webhook", "wh" + "sec_", 32, _ALNUM),
    ]:
        s = _r(n, alphabet)
        c[name] = (prefix + s, s)
    s = _r(24)
    c["labelled_with_a_space"] = (f"VERCEL_TOKEN {s}", s)
    s = _r(32)
    c["header_with_a_space"] = (f"X-Api-Key {s}", s)
    s = _r(16)
    c["env_pass"] = (f"DB_PASS={s}", s)
    s = _r(64, _HEX)
    c["env_private_key_hex"] = (f"PRIVATE_KEY={s}", s)
    s = _r(32, _HEX)
    c["env_encryption_key"] = (f"ENCRYPTION_KEY={s}", s)
    s = _r(32, _HEX)
    c["env_signing_key"] = (f"JWT_SIGNING_KEY={s}", s)
    c["quoted_passphrase"] = ('PASSWORD="correct horse battery staple"', "battery staple")
    s = _r(12)
    c["mysql_attached"] = (f"mysql -u root -p{s} prod", s)
    s = _r(12)
    c["cli_password_space"] = (f"psql --password {s} -h db", s)
    s = _r(12)
    c["curl_user"] = (f"curl -u admin:{s} https://api.example", s)
    s = _r(40)
    c["auth_token_scheme"] = (f"Authorization: Token {s}", s)
    s = _r(32)
    c["cookie_session"] = (f"Cookie: theme=dark; sessionid={s}", s)
    s = _r(12)
    c["prose_password_for"] = (f"the password for prod is {s}", s)
    s = _r(12)
    c["pw_colon"] = (f"pw: {s}", s)
    return c


CORPUS = _corpus()
CORPUS_KEPT = [  # left as written on purpose: each reads as ordinary content
    ("sha256_digest", "sha256 d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"),
    ("token_count", "token=4096 limit reached"),
    ("max_tokens", "max_tokens=4096"),
    ("sklearn", "sk-learn-pipeline-tutorial-notes"),
    ("camel_case", "parseLongMemEvalResultsForQuestion2Ids is too long a name"),
    ("model_path", "BAAI/bge-reranker-v2-m3/snapshots/953dc6f6f85a1b2c in the cache"),
    ("path", "see home/dana/Projects2026/memTREE/tests/fixtures/v020 first"),
    ("photo", "IMG_20261222_103045_HDR_Portrait2Mode.jpg"),
    ("docker_uid", "docker run -u 1000:1000 app"),
    ("ssh_port", "ssh -p 2222 dana@host"),
    ("mysql_prompt", "mysql -u root -p prod"),
    ("session_heading", "Session: Tuesday at 10, room 2"),
    ("labelled_word", "the API_KEY variable lives in the vault"),
]


@pytest.mark.parametrize("label", CORPUS)
def test_every_corpus_format_is_masked(label):
    text, secret = CORPUS[label]
    clean, found = redact(f"note: {text} end")
    assert secret not in clean, f"{label}: kept as {clean!r}"
    assert found and clean.startswith("note: ") and clean.endswith(" end")


@pytest.mark.parametrize("label,text", CORPUS_KEPT, ids=[c[0] for c in CORPUS_KEPT])
def test_corpus_lookalikes_are_kept(label, text):
    assert redact(text) == (text, []), label


@pytest.mark.parametrize("length", [32, 40, 64])
@pytest.mark.parametrize("alphabet", [_ALNUM, _B64, _ALNUM + "-_"], ids=["alnum", "b64", "url"])
def test_unlabelled_random_keys_are_masked_at_the_measured_rate(length, alphabet):
    """A key pasted with no name beside it (an AWS secret from a console) can only be
    told by how random it reads, so a few in a hundred read as words and are kept."""
    keys = [_r(length, alphabet) for _ in range(1000)]
    masked = sum(k not in redact(f"key {k} here")[0] for k in keys)
    assert masked >= 950, f"{masked}/1000"


@pytest.mark.parametrize(
    "run",
    [
        "Authorization: Token ",
        "Cookie: a=",
        "mysql -p",
        "--password ",
        'PASSWORD="',
        "AKIA",
        "A1b",
        "a/B2",
        "gl" + "pat-",
        "S" + "G.",
        "the password for ",
        "curl -u a:",
        "X-Api-Key ",
        "MY_TOKEN ",
        "+",  # key body and separator at once: 17 s at 32k characters before
        "sk-",  # every `sk-` was a start, each rescanning the rest
        "+" * 40 + "!-----END RSA " + "PRIVATE KEY-----",  # footers with no key body
    ],
)
def test_new_rules_stay_linear(run):
    started = time.perf_counter()
    redact(run * (160_000 // len(run)))
    assert time.perf_counter() - started < 1.0


def test_scan_lists_stored_memories_the_redactor_would_mask(capsys):
    """A store written before a rule existed can hold what the rule now masks:
    `memtree scan` names each such memory, so it can be purged."""
    from memtree.cli import main
    from memtree.store import Store

    leaked = "gl" + "pat-" + _r(20)
    with Store("scan") as st:
        bad = st.add(f"deploy with {leaked}")
        sourced = st.add("a plain note", source=f"from {leaked}")
        st.add("nothing secret here")
    assert main(["scan", "--project", "scan"]) == 0
    out = capsys.readouterr().out
    assert bad in out and sourced in out and "gitlab_token" in out
    assert leaked not in out
    assert "memtree purge --project scan --yes" in out


def test_scan_reads_a_store_it_cannot_write(capsys):
    """`scan` is read-only: opening a `Store` would run the schema step, switch the
    journal and change permissions."""
    from memtree.cli import main
    from memtree.project import project_db_path
    from memtree.store import Store

    with Store("ro") as st:
        st.add("gl" + "pat-" + _r(20))
    path = project_db_path("ro")
    before = path.read_bytes()
    path.chmod(0o400)
    try:
        assert main(["scan", "--project", "ro"]) == 0
        assert "gitlab_token" in capsys.readouterr().out
        assert path.read_bytes() == before
    finally:
        path.chmod(0o600)


def test_scan_of_a_clean_store_says_so(capsys):
    from memtree.cli import main
    from memtree.store import Store

    with Store("clean") as st:
        st.add("nothing secret here")
    assert main(["scan", "--project", "clean"]) == 0
    assert "no stored text the redactor would mask" in capsys.readouterr().out
