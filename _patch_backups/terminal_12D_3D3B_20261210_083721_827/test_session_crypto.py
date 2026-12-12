import hashlib
import pathlib
import sqlite3
import sys
import uuid

root = pathlib.Path(sys.argv[1]).resolve()
services = root / "services"

sys.path.insert(0, str(root))

checks = 0

def ok(value, message):
    global checks
    if not value:
        raise AssertionError(message)
    checks += 1
    print("PASS:", message, flush=True)

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()

expected = {
    "terminal_session_crypto_v1.py":
        "8B11A1274AAA44D95283DA806E1F3138FCBBA89F7CAD076651622E0D2BA05287",
    "terminal_maintenance_http_v1.py":
        "F48EBE56B9CF63042DEE766C5FDDB853641A3D82327702531BA5B8F15041E3C3",
    "terminal_maintenance_payload_v1.py":
        "D5326D45B3D58BBD9746056014500250DF7BDA85E06A80C2A07B289E6FA3EE61",
    "terminal_maintenance_admin_v1.py":
        "64BA3D8EA66E2DCC9CEB84B1EDDB2FA376F9C9927CF1210A1C4040D860AA3248",
    "terminal_session_runtime_guard_v1.py":
        "307F634C73A715315580D618B115F0CFF69C6F8DF437FC4DAD62C87B3CF14616",
}

for name, digest in expected.items():
    ok(
        sha(services / name) == digest,
        "Checkpoint: " + name
    )

protected = {
    path: sha(path)
    for path in services.rglob("*.py")
}

from services import terminal_session_crypto_v1 as crypto

from services.terminal_session_authorization_v1 import (
    TerminalSessionAuthorization,
    action_identity,
    action_message,
)

from services.terminal_maintenance_payload_v1 import (
    ACTIONS,
    canonical_bytes,
    decode_signed,
)

from cryptography.hazmat.primitives import (
    hashes,
    serialization,
)

from cryptography.hazmat.primitives.asymmetric import ec

ok(True, "Actual authorization implementation imported")

for action in ACTIONS.values():
    ok(
        action_identity(action) == action,
        "Existing action contract accepts: " + action
    )

for action in (
    "ENROLLMENT_GET",
    "ENROLLMENT_CONFIRM",
    "ENROLLMENT_RECOVERY",
):
    ok(
        action_identity(action) == action,
        "Existing enrollment action preserved: " + action
    )

db = sqlite3.connect(":memory:")

db.execute("PRAGMA foreign_keys=ON")
db.execute("PRAGMA recursive_triggers=ON")

db.executescript("""
CREATE TABLE wccr_terminals_v1 (
    id INTEGER PRIMARY KEY,
    terminal_uid TEXT NOT NULL UNIQUE,
    scanner_uid TEXT NOT NULL,
    enabled INTEGER NOT NULL
);

CREATE TABLE wccr_terminal_device_keys_v1 (
    key_id TEXT PRIMARY KEY,
    terminal_id INTEGER NOT NULL
        REFERENCES wccr_terminals_v1(id),
    public_key_der BLOB NOT NULL,
    public_key_sha256 TEXT NOT NULL,
    status TEXT NOT NULL,
    revoked_at INTEGER
);

CREATE TABLE wccr_terminal_sessions_v1 (
    session_id TEXT PRIMARY KEY,
    terminal_id INTEGER NOT NULL
        REFERENCES wccr_terminals_v1(id),
    terminal_uid TEXT NOT NULL,
    scanner_uid TEXT NOT NULL,
    key_id TEXT NOT NULL
        REFERENCES wccr_terminal_device_keys_v1(key_id),
    key_sha256 TEXT NOT NULL,
    token_sha256 TEXT NOT NULL,
    issued_at INTEGER NOT NULL,
    expires_at INTEGER NOT NULL,
    revoked_at INTEGER
);

CREATE TABLE wccr_terminal_session_requests_v1 (
    request_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL
        REFERENCES wccr_terminal_sessions_v1(session_id),
    issued_at INTEGER NOT NULL,
    accepted_at INTEGER NOT NULL
);

CREATE TABLE wccr_terminal_session_clock_v1 (
    id INTEGER PRIMARY KEY,
    last_seen INTEGER NOT NULL
);

CREATE TABLE test_operation_receipts (
    request_id TEXT PRIMARY KEY,
    action TEXT NOT NULL
);
""")

now = 1800000000

terminal_uid = "WCCR-TERMINAL-TEST"
scanner_uid = "AA:BB:CC:DD:EE:FF"

key_id = str(uuid.uuid4())
session_id = str(uuid.uuid4())

token = crypto.new_session_token()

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

digest = hashlib.sha256(public_der).hexdigest()

db.execute(
    "INSERT INTO wccr_terminals_v1 VALUES (?,?,?,?)",
    (1, terminal_uid, scanner_uid, 1)
)

db.execute(
    """
    INSERT INTO wccr_terminal_device_keys_v1
    VALUES (?,?,?,?,?,?)
    """,
    (
        key_id,
        1,
        public_der,
        digest,
        "active",
        None,
    )
)

db.execute(
    """
    INSERT INTO wccr_terminal_sessions_v1
    VALUES (?,?,?,?,?,?,?,?,?,?)
    """,
    (
        session_id,
        1,
        terminal_uid,
        scanner_uid,
        key_id,
        digest,
        crypto.token_digest(token),
        now - 10,
        now - 10 + crypto.SESSION_TTL,
        None,
    )
)

db.execute(
    """
    INSERT INTO wccr_terminal_session_clock_v1
    VALUES (1,?)
    """,
    (now - 10,)
)

db.commit()

# Only the deployment trust-policy lookup is isolated.
# Real signature verification, SQL key lookup,
# session validation, replay protection and
# transaction implementation remain unchanged.

class IsolatedAuthorization(
    TerminalSessionAuthorization
):
    def _policy(self):
        if self.conn is not db:
            raise AssertionError(
                "Non-test database forbidden"
            )

guard = IsolatedAuthorization(
    db,
    clock=lambda: now,
)

ok(
    guard.execute.__func__
    is TerminalSessionAuthorization.execute,
    "Real authorization execute implementation"
)

ok(
    guard._transaction.__func__
    is TerminalSessionAuthorization._transaction,
    "Real transaction implementation"
)

ok(
    guard._active_key.__func__
    is TerminalSessionAuthorization._active_key,
    "Real active key lookup"
)

ok(
    db.execute(
        "PRAGMA database_list"
    ).fetchone()[2] == "",
    "Database is memory-only"
)

approval_id = "a" * 64

def make_request(
    action,
    ids=None,
    signer=None,
    **changes
):
    if ids is None:
        ids = [1,2,3]

    if signer is None:
        signer = private_key

    data = {
        "session_id": session_id,
        "terminal_uid": terminal_uid,
        "scanner_uid": scanner_uid,
        "key_id": key_id,
        "session_token": token,
        "request_id": str(uuid.uuid4()),
        "issued_at": now,
        "action": ACTIONS[action],
        "payload": canonical_bytes(
            action,
            {
                "approval_id": approval_id,
                "physical_inventory": ids,
            }
        ),
    }

    data.update(changes)

    data["signature_der"] = signer.sign(
        action_message(**data),
        ec.ECDSA(hashes.SHA256()),
    )

    return data

def operation(connection, context, payload):
    if connection is not db:
        raise AssertionError("Wrong database")

    if not connection.in_transaction:
        raise AssertionError("Transaction missing")

    action = next(
        name
        for name, value in ACTIONS.items()
        if value == context["action"]
    )

    decoded = decode_signed(action, payload)

    if decoded["approval_id"] != approval_id:
        raise ValueError("Wrong approval")

    connection.execute(
        """
        INSERT INTO test_operation_receipts
        VALUES (?,?)
        """,
        (
            context["request_id"],
            context["action"],
        )
    )

    return {
        "state": "verified",
        "action": context["action"],
        "inventory": decoded["physical_inventory"],
    }

def execute(data, expected_action=None, callback=None):
    if expected_action is None:
        expected_action = data["action"]

    if callback is None:
        callback = operation

    return guard.execute(
        **data,
        expected_action=expected_action,
        operation=callback,
    )

def snapshot():
    return tuple(db.iterdump())

def rejected(data, message, expected_action=None):
    before = snapshot()

    try:
        execute(data, expected_action)

    except crypto.SessionRejected:
        ok(True, message)

    else:
        raise AssertionError(
            "Unexpected acceptance: " + message
        )

    ok(
        snapshot() == before,
        "Rejected request left no writes: " + message
    )

    ok(
        not db.in_transaction,
        "Transaction closed: " + message
    )

try:
    for action in ACTIONS:
        request = make_request(action)

        result = execute(request)

        ok(
            result == {
                "state": "verified",
                "action": ACTIONS[action],
                "inventory": [1,2,3],
            },
            "Real signed session accepted: " + action
        )

        ok(
            db.execute(
                """
                SELECT COUNT(*)
                FROM wccr_terminal_session_requests_v1
                WHERE request_id=?
                """,
                (request["request_id"],)
            ).fetchone()[0] == 1,
            "Request ID persisted: " + action
        )

        rejected(
            request,
            "Replay rejected: " + action
        )

        rejected(
            make_request(action, signer=wrong_key),
            "Wrong ECDSA key rejected: " + action
        )

        modified = make_request(action)

        modified["payload"] = canonical_bytes(
            action,
            {
                "approval_id": approval_id,
                "physical_inventory": [1,2],
            }
        )

        rejected(
            modified,
            "Modified signed inventory rejected: " + action
        )

    action = "maintenance.dispatch"

    request = make_request(action)

    rejected(
        request,
        "Cross-action expected action rejected",
        ACTIONS["maintenance.confirm"]
    )

    modified = make_request(action)

    modified["action"] = ACTIONS[
        "maintenance.confirm"
    ]

    rejected(
        modified,
        "Cross-action signature rejected"
    )

    rejected(
        make_request(
            action,
            session_token="f"*64,
        ),
        "Wrong session token rejected"
    )

    rejected(
        make_request(
            action,
            scanner_uid="11:22:33:44:55:66",
        ),
        "Wrong scanner rejected"
    )

    rejected(
        make_request(
            action,
            terminal_uid="OTHER-TERMINAL",
        ),
        "Wrong terminal rejected"
    )

    rejected(
        make_request(
            action,
            key_id=str(uuid.uuid4()),
        ),
        "Wrong key identity rejected"
    )

    rejected(
        make_request(
            action,
            session_id=str(uuid.uuid4()),
        ),
        "Unknown session rejected"
    )

    rejected(
        make_request(
            action,
            issued_at=now-31,
        ),
        "Stale signed request rejected"
    )

    rejected(
        make_request(
            action,
            issued_at=now+6,
        ),
        "Future signed request rejected"
    )

    db.execute(
        "UPDATE wccr_terminals_v1 SET enabled=0"
    )
    db.commit()

    rejected(
        make_request(action),
        "Disabled terminal rejected"
    )

    db.execute(
        "UPDATE wccr_terminals_v1 SET enabled=1"
    )
    db.commit()

    db.execute(
        """
        UPDATE wccr_terminal_device_keys_v1
        SET revoked_at=?
        """,
        (now,)
    )
    db.commit()

    rejected(
        make_request(action),
        "Revoked device key rejected"
    )

    db.execute(
        """
        UPDATE wccr_terminal_device_keys_v1
        SET revoked_at=NULL
        """
    )
    db.commit()

    db.execute(
        """
        UPDATE wccr_terminal_sessions_v1
        SET revoked_at=?
        """,
        (now,)
    )
    db.commit()

    rejected(
        make_request(action),
        "Revoked session rejected"
    )

    db.execute(
        """
        UPDATE wccr_terminal_sessions_v1
        SET revoked_at=NULL
        """
    )
    db.commit()

    # Failure inside the trusted operation must roll
    # back both the operation and replay record.

    request = make_request(action)
    before = snapshot()

    def failing_operation(connection, context, payload):
        operation(connection, context, payload)
        raise RuntimeError("Injected operation failure")

    try:
        execute(
            request,
            callback=failing_operation
        )

    except RuntimeError as exc:
        ok(
            str(exc) == "Injected operation failure",
            "Injected operation failure propagated"
        )

    else:
        raise AssertionError(
            "Injected failure unexpectedly accepted"
        )

    ok(
        snapshot() == before,
        "Complete transaction rollback verified"
    )

    ok(
        not db.in_transaction,
        "Failed operation transaction closed"
    )

    ok(
        execute(request)["state"] == "verified",
        "Retry after rolled-back operation accepted"
    )

    rejected(
        request,
        "Committed retry cannot be replayed"
    )

    result = execute(
        make_request(
            "maintenance.confirm",
            ids=[]
        )
    )

    ok(
        result["inventory"] == [],
        "Signed empty scanner inventory accepted"
    )

    ok(
        db.execute(
            "PRAGMA foreign_key_check"
        ).fetchall() == [],
        "Isolated database foreign keys valid"
    )

    ok(
        db.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0] == "ok",
        "Isolated database integrity verified"
    )

    request_count = db.execute(
        """
        SELECT COUNT(*)
        FROM wccr_terminal_session_requests_v1
        """
    ).fetchone()[0]

    receipt_count = db.execute(
        """
        SELECT COUNT(*)
        FROM test_operation_receipts
        """
    ).fetchone()[0]

    ok(
        request_count == receipt_count == 5,
        "Exactly five committed authorized operations"
    )

finally:
    db.close()

ok(
    all(
        path.is_file()
        and sha(path) == digest
        for path, digest in protected.items()
    ),
    "All production service sources unchanged"
)

print("PROTECTED_SERVICE_FILES:", len(protected))
print("CORE_TESTS_PASS=" + str(checks))
print("CRYPTO_REGISTRY_CHANGE_REQUIRED=NO")
print("REAL_SESSION_AUTHORIZATION_TEST=PASS")
print("REAL_ECDSA_SESSION_TEST=PASS")
print("REPLAY_PROTECTION_TEST=PASS")
print("TRANSACTION_ROLLBACK_TEST=PASS")
print("PRODUCTION_TRUST_POLICY_TEST=PENDING")
print("FULL_GUARDED_MAINTENANCE_TEST=PENDING")
print("HTTP_ROUTES_REGISTERED=NO")
print("PRODUCTION_SOURCE_WRITES=0")
print("PRODUCTION_DATABASE_WRITES=0")
print("SCANNER_COMMANDS_SENT=0")
print("LIVE_DELETE_ENABLED=NO")