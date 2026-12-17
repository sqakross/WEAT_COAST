import sys
import json
import uuid
import time
import hashlib
import secrets
import sqlite3

from pathlib import Path
from unittest.mock import patch

root = Path(sys.argv[1])
sys.path.insert(0, str(root))

from cryptography.hazmat.primitives import (
    hashes,
    serialization,
)

from cryptography.hazmat.primitives.asymmetric import ec

admin = WCCR_CANDIDATE
from services import terminal_session_crypto_v1 as crypto

from services.terminal_session_authorization_v1 import (
    TerminalSessionAuthorization,
    action_message,
)

from services.terminal_session_runtime_guard_v1 import (
    GuardedTerminalSessionAuthorization,
)

from services.terminal_admin_session_binding_v1 import (
    BoundAdminSessions as TerminalAdminSessions,
)

from services import terminal_admin_session_binding_v1 as sessions_module


def check(condition, label):

    if not condition:
        raise AssertionError(label)

    print("PASS:", label)


def rejected(callback, label):

    try:
        callback()

    except crypto.SessionRejected:

        print("PASS:", label)
        return

    raise AssertionError(label)


def new_uuid():
    return str(uuid.uuid4())


db = sqlite3.connect(":memory:")

db.execute("PRAGMA foreign_keys=ON")

db.executescript("""
CREATE TABLE wccr_terminal_sessions_v1 (
    session_id TEXT PRIMARY KEY,
    terminal_id INTEGER NOT NULL,
    terminal_uid TEXT NOT NULL,
    scanner_uid TEXT NOT NULL,
    key_id TEXT NOT NULL,
    key_sha256 TEXT NOT NULL,
    token_sha256 TEXT NOT NULL,
    issued_at INTEGER NOT NULL,
    expires_at INTEGER NOT NULL,
    revoked_at INTEGER
);

CREATE TABLE wccr_terminal_session_requests_v1 (
    request_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    issued_at INTEGER NOT NULL,
    accepted_at INTEGER NOT NULL,
    FOREIGN KEY(session_id)
        REFERENCES wccr_terminal_sessions_v1(session_id)
);
""")

private_key = ec.generate_private_key(
    ec.SECP256R1()
)

wrong_key = ec.generate_private_key(
    ec.SECP256R1()
)

public_der = private_key.public_key().public_bytes(
    serialization.Encoding.DER,
    serialization.PublicFormat.SubjectPublicKeyInfo,
)

key_hash = hashlib.sha256(
    public_der
).hexdigest()

session_id = new_uuid()
key_id = new_uuid()

terminal_uid = "TEST-TERMINAL"
scanner_uid = "02:00:00:00:00:01"

session_token = secrets.token_hex(32)

now = int(time.time())

token_hash = crypto.token_digest(
    session_token
)

db.execute("""
INSERT INTO wccr_terminal_sessions_v1
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
""", (
    session_id,
    1,
    terminal_uid,
    scanner_uid,
    key_id,
    key_hash,
    token_hash,
    now,
    now + crypto.SESSION_TTL,
))

db.commit()


class IsolatedGuard(
    GuardedTerminalSessionAuthorization
):

    def __init__(self, connection):

        self.conn = connection

    def _transaction(self, operation):

        # Isolated transaction fixture.
        # The real authorization execute() and ECDSA
        # verification remain unchanged.

        assert not self.conn.in_transaction

        self.conn.execute("BEGIN IMMEDIATE")

        try:

            result = operation()

            assert self.conn.in_transaction

            self.conn.commit()

            return result

        except BaseException:

            self.conn.rollback()
            raise

    def _now(self):

        return now

    def _advance(self, value):

        assert value == now

    def _active_key(
        self,
        supplied_terminal,
        supplied_scanner,
        supplied_hash,
    ):

        crypto.require(
            supplied_terminal == terminal_uid
        )

        crypto.require(
            supplied_scanner == scanner_uid
        )

        crypto.require(
            supplied_hash == key_hash
        )

        return (
            1,
            key_id,
            public_der,
            key_hash,
        )


check(
    IsolatedGuard.execute
    is TerminalSessionAuthorization.execute,
    "Actual authorization execute implementation",
)

clock = [1000.0]

sessions = TerminalAdminSessions(
    clock=lambda: clock[0]
)

allowed = {101, 102}

fingerprints = {
    10: 101,
    11: 101,
    20: 102,
    30: 103,
}


def identity(
    connection,
    *,
    terminal_uid,
    fingerprint_id,
    account_active,
):

    assert connection is db
    assert connection.in_transaction

    user_id = fingerprints.get(fingerprint_id)

    if (
        user_id not in allowed
        or not account_active(user_id)
    ):

        raise sessions_module.AdminIdentityRejected(
            "Access denied"
        )

    return {
        "user_id": user_id,
        "terminal_uid": terminal_uid,
        "fingerprint_id": fingerprint_id,
    }


service = admin.AdminHttpService(
    account_active=lambda conn, uid: (
        conn is db and uid in allowed
    ),
    sessions=sessions,
)


def signed_request(
    action,
    payload,
    *,
    signing_key=private_key,
    issued_at=None,
):

    data = {
        "session_id": session_id,
        "terminal_uid": terminal_uid,
        "scanner_uid": scanner_uid,
        "key_id": key_id,
        "session_token": session_token,
        "request_id": new_uuid(),
        "issued_at": (
            now if issued_at is None else issued_at
        ),
        "action": admin.ACTIONS[action],
        "payload": admin.canonical_bytes(
            action,
            payload,
        ),
    }

    from cryptography.hazmat.primitives.asymmetric.utils import (
        decode_dss_signature,
        encode_dss_signature,
    )

    signature = signing_key.sign(
        action_message(**data),
        ec.ECDSA(hashes.SHA256()),
    )

    r, s = decode_dss_signature(signature)

    if s > crypto.P256_ORDER // 2:
        s = crypto.P256_ORDER - s

    data["signature_der"] = encode_dss_signature(r, s)

    return data


def execute(action, data):

    return service.execute(
        db,
        data,
        action,
    )


def send(action, payload, **kwargs):

    return execute(
        action,
        signed_request(
            action,
            payload,
            **kwargs,
        ),
    )


def request_count():

    return db.execute("""
        SELECT COUNT(*)
        FROM wccr_terminal_session_requests_v1
    """).fetchone()[0]


def envelope(data, payload):

    return json.dumps({
        "session_id": data["session_id"],
        "terminal_uid": data["terminal_uid"],
        "scanner_uid": data["scanner_uid"],
        "key_id": data["key_id"],
        "session_token": data["session_token"],
        "request_id": data["request_id"],
        "issued_at": data["issued_at"],
        "signature_hex": data["signature_der"].hex(),
        "payload": payload,
    }, separators=(",", ":")).encode("utf-8")


with patch.object(
    admin,
    "GuardedTerminalSessionAuthorization",
    IsolatedGuard,
), patch.object(
    sessions_module,
    "resolve_admin_identity",
    side_effect=identity,
):

    # Real ECDSA verification.
    # Actual HTTP envelope parser.

    data = signed_request(
        "admin.begin",
        {},
    )

    raw = envelope(data, {})

    parsed = admin.parse_request(
        raw,
        "admin.begin",
    )

    check(
        parsed == data,
        "Actual HTTP envelope parser",
    )

    result = execute(
        "admin.begin",
        parsed,
    )

    challenge = result["challenge"]

    check(
        result["expires_in"] == 30,
        "Real signed ADMIN_BEGIN",
    )

    check(
        request_count() == 1,
        "Accepted request recorded",
    )

    rejected(
        lambda: execute(
            "admin.begin",
            parsed,
        ),
        "Real signed request replay rejected",
    )

    check(
        request_count() == 1,
        "Replay creates no additional request",
    )

    # Wrong private key.

    bad = signed_request(
        "admin.complete",
        {
            "challenge": challenge,
            "fingerprint_id": 10,
        },
        signing_key=wrong_key,
    )

    rejected(
        lambda: execute(
            "admin.complete",
            bad,
        ),
        "Wrong ECDSA private key rejected",
    )

    # Payload changed after signing.

    tampered = signed_request(
        "admin.complete",
        {
            "challenge": challenge,
            "fingerprint_id": 10,
        },
    )

    tampered["payload"] = admin.canonical_bytes(
        "admin.complete",
        {
            "challenge": challenge,
            "fingerprint_id": 20,
        },
    )

    rejected(
        lambda: execute(
            "admin.complete",
            tampered,
        ),
        "Modified fingerprint payload rejected",
    )

    # Expired signed request.

    rejected(
        lambda: send(
            "admin.complete",
            {
                "challenge": challenge,
                "fingerprint_id": 10,
            },
            issued_at=now - 31,
        ),
        "Expired signed request rejected",
    )

    check(
        request_count() == 1,
        "Rejected signatures do not commit requests",
    )

    # Original valid challenge remains usable.

    result = send(
        "admin.complete",
        {
            "challenge": challenge,
            "fingerprint_id": 10,
        },
    )

    token = result["session_token"]

    check(
        result["user_id"] == 101,
        "Real signed ADMIN_COMPLETE",
    )

    check(
        result["idle_timeout"] == 30,
        "Admin session timeout preserved",
    )

    rejected(
        lambda: send(
            "admin.complete",
            {
                "challenge": challenge,
                "fingerprint_id": 10,
            },
        ),
        "Consumed challenge rejected",
    )

    # Signed logout.

    result = send(
        "admin.close",
        {"session_token": token},
    )

    check(
        result["closed"] is True,
        "Real signed ADMIN_CLOSE",
    )

    rejected(
        lambda: send(
            "admin.close",
            {"session_token": token},
        ),
        "Repeated signed ADMIN_CLOSE rejected",
    )

    rejected(
        lambda: send(
            "admin.catalog",
            {"session_token": token},
        ),
        "Closed admin token cannot authorize catalog",
    )

    check(
        not db.in_transaction,
        "Rejected closed token leaves no transaction",
    )

    # Delegated employee.

    challenge = send(
        "admin.begin",
        {},
    )["challenge"]

    result = send(
        "admin.complete",
        {
            "challenge": challenge,
            "fingerprint_id": 20,
        },
    )

    check(
        result["user_id"] == 102,
        "Delegated employee signed authentication",
    )

    # Unauthorized employee.

    challenge = send(
        "admin.begin",
        {},
    )["challenge"]

    rejected(
        lambda: send(
            "admin.complete",
            {
                "challenge": challenge,
                "fingerprint_id": 30,
            },
        ),
        "Unauthorized employee rejected",
    )

    # Revoked terminal session.

    db.execute("""
        UPDATE wccr_terminal_sessions_v1
        SET revoked_at=?
        WHERE session_id=?
    """, (now, session_id))

    db.commit()

    rejected(
        lambda: send(
            "admin.begin",
            {},
        ),
        "Revoked terminal session rejected",
    )

    check(
        not db.in_transaction,
        "No leaked SQLite transaction",
    )

    check(
        db.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0] == "ok",
        "SQLite integrity",
    )

    check(
        not db.execute(
            "PRAGMA foreign_key_check"
        ).fetchall(),
        "SQLite foreign key integrity",
    )

db.close()

print("=" * 76)
print("ECDSA SIGNATURE VERIFICATION: ACTUAL")
print("AUTHORIZATION EXECUTE: ACTUAL")
print("HTTP ENVELOPE PARSER: ACTUAL")
print("ADMIN SESSION SERVICE: ACTUAL")
print("RUNTIME POLICY AND KEY LOOKUP: FIXTURES")
print("TRANSACTION WRAPPER: ISOLATED FIXTURE")
print("BIOMETRIC IDENTITY RESOLVER: MOCKED")
print("DATABASE: MEMORY ONLY")
print("CORE REAL SIGNATURE TESTS: PASS")
print("=" * 76)