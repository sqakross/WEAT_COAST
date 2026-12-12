import ast
import hashlib
import importlib.util
import inspect
import json
import os
import pathlib
import sqlite3
import sys
import uuid

root = pathlib.Path(sys.argv[1]).resolve()
work = pathlib.Path(sys.argv[2]).resolve()

sys.path.insert(0, str(root))

services = root / "services"

target = services / "terminal_scanner_inventory_runtime_v1.py"

checks = 0

def ok(value, message):
    global checks
    if not value:
        raise AssertionError(message)
    checks += 1
    print("PASS:", message, flush=True)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()

expected = {
    "terminal_scanner_inventory_payload_v1.py":
        "8109BBF53F28C0726A3D6A07E0DD92D6D4576641ACEC6E9926D105B71F356BFD",

    "terminal_maintenance_http_v1.py":
        "0C3D75D75227136B2EB246FA644E9AA5BD45BDD11E83F52599430A15FCDF3AE8",

    "terminal_session_authorization_v1.py":
        "C14BA5F126773EFB465DF8F34819BE0B9807CDB582D0CD6EDA5A16105C77B712",

    "terminal_session_runtime_guard_v1.py":
        "307F634C73A715315580D618B115F0CFF69C6F8DF437FC4DAD62C87B3CF14616",
}

for name, digest in expected.items():
    ok(
        sha(services / name) == digest,
        "Checkpoint: " + name
    )

ok(
    sha(root / "mobile_api" / "enrollment_http_v27.py") ==
    "3F7C674B5D830FB48B055D946F263B1ED67710C90D2CB0937EE305BC400239F9",
    "ERP route checkpoint"
)

ok(not target.exists(), "New runtime target absent")

protected = {
    path: sha(path)
    for directory in (
        services,
        root / "mobile_api",
        root / "inventory",
        root / "migrations",
    )
    for path in directory.rglob("*.py")
}

module_source = r"""
import hashlib
import json
import sqlite3

from services import terminal_session_crypto_v1 as crypto

from services.terminal_session_runtime_guard_v1 import (
    GuardedTerminalSessionAuthorization,
)

from services.terminal_scanner_inventory_payload_v1 import (
    SIGNED_ACTION,
    canonical_bytes,
    decode_signed,
    validate_freshness,
)

TABLE = "wccr_terminal_scanner_inventory_v1"

MAX_SNAPSHOT_AGE = 30

SCHEMA = '''
CREATE TABLE wccr_terminal_scanner_inventory_v1 (
    terminal_id INTEGER PRIMARY KEY,
    terminal_uid TEXT NOT NULL,
    scanner_uid TEXT NOT NULL,
    key_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    request_id TEXT NOT NULL UNIQUE,
    captured_at INTEGER NOT NULL,
    issued_at INTEGER NOT NULL,
    accepted_at INTEGER NOT NULL,
    physical_count INTEGER NOT NULL,
    inventory_json TEXT NOT NULL,
    payload_sha256 TEXT NOT NULL,

    CHECK (terminal_id > 0),
    CHECK (captured_at > 0),
    CHECK (captured_at <= issued_at),
    CHECK (issued_at <= accepted_at),
    CHECK (accepted_at - captured_at <= 30),
    CHECK (physical_count BETWEEN 0 AND 256),
    CHECK (length(payload_sha256) = 64),

    FOREIGN KEY (terminal_id)
        REFERENCES wccr_terminals_v1(id),

    FOREIGN KEY (key_id)
        REFERENCES wccr_terminal_device_keys_v1(key_id)
)
'''

UPDATE_GUARD = '''
CREATE TRIGGER wccr_scanner_inventory_update_guard_v1
BEFORE UPDATE ON wccr_terminal_scanner_inventory_v1
BEGIN
    SELECT CASE WHEN
        NEW.terminal_id != OLD.terminal_id
        OR NEW.accepted_at < OLD.accepted_at
        OR NEW.captured_at < OLD.captured_at
        OR NEW.request_id = OLD.request_id
    THEN RAISE(ABORT, 'Invalid inventory replacement')
    END;
END
'''

STATEMENTS = (
    SCHEMA,
    UPDATE_GUARD,
)


def require(condition):
    if not condition:
        raise ValueError("Scanner inventory rejected")


def transaction(connection):

    require(isinstance(connection, sqlite3.Connection))
    require(connection.in_transaction)

    require(
        connection.execute(
            "PRAGMA foreign_keys"
        ).fetchone()[0] == 1
    )


def install(connection):

    transaction(connection)

    for statement in STATEMENTS:
        connection.execute(statement)


def active_identity(
    connection,
    terminal_id,
    terminal_uid,
    scanner_uid,
    key_id,
):

    rows = connection.execute(
        """
        SELECT t.id
        FROM wccr_terminals_v1 AS t
        JOIN wccr_terminal_device_keys_v1 AS k
          ON k.terminal_id = t.id
        WHERE t.id = ?
          AND t.terminal_uid = ?
          AND t.scanner_uid = ?
          AND t.enabled = 1
          AND k.key_id = ?
          AND k.status = 'active'
          AND k.revoked_at IS NULL
        """,
        (
            terminal_id,
            terminal_uid,
            scanner_uid,
            key_id,
        ),
    ).fetchall()

    require(len(rows) == 1)


def store_verified(
    connection,
    *,
    context,
    signed_payload,
    issued_at,
):

    transaction(connection)

    require(type(context) is dict)
    require(context.get("action") == SIGNED_ACTION)

    terminal_id = context["terminal_id"]
    terminal_uid = context["terminal_uid"]
    scanner_uid = context["scanner_uid"]
    key_id = context["key_id"]
    session_id = context["session_id"]
    request_id = context["request_id"]
    accepted_at = context["accepted_at"]

    require(type(terminal_id) is int and terminal_id > 0)

    for value in (
        terminal_uid,
        scanner_uid,
        key_id,
        session_id,
        request_id,
    ):
        require(
            type(value) is str
            and 0 < len(value) <= 256
        )

    payload = validate_freshness(
        decode_signed(signed_payload),
        issued_at=issued_at,
        accepted_at=accepted_at,
    )

    active_identity(
        connection,
        terminal_id,
        terminal_uid,
        scanner_uid,
        key_id,
    )

    captured_at = payload["captured_at"]

    previous = connection.execute(
        """
        SELECT captured_at, accepted_at, request_id
        FROM wccr_terminal_scanner_inventory_v1
        WHERE terminal_id = ?
        """,
        (terminal_id,),
    ).fetchone()

    if previous is not None:

        require(captured_at >= previous[0])
        require(accepted_at >= previous[1])
        require(request_id != previous[2])

    inventory_json = json.dumps(
        payload["physical_inventory"],
        separators=(",", ":"),
        ensure_ascii=True,
    )

    digest = hashlib.sha256(
        signed_payload
    ).hexdigest()

    connection.execute(
        """
        INSERT INTO wccr_terminal_scanner_inventory_v1 (
            terminal_id,
            terminal_uid,
            scanner_uid,
            key_id,
            session_id,
            request_id,
            captured_at,
            issued_at,
            accepted_at,
            physical_count,
            inventory_json,
            payload_sha256
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)

        ON CONFLICT(terminal_id) DO UPDATE SET
            terminal_uid = excluded.terminal_uid,
            scanner_uid = excluded.scanner_uid,
            key_id = excluded.key_id,
            session_id = excluded.session_id,
            request_id = excluded.request_id,
            captured_at = excluded.captured_at,
            issued_at = excluded.issued_at,
            accepted_at = excluded.accepted_at,
            physical_count = excluded.physical_count,
            inventory_json = excluded.inventory_json,
            payload_sha256 = excluded.payload_sha256
        """,
        (
            terminal_id,
            terminal_uid,
            scanner_uid,
            key_id,
            session_id,
            request_id,
            captured_at,
            issued_at,
            accepted_at,
            payload["physical_count"],
            inventory_json,
            digest,
        ),
    )

    return {
        "state": "accepted",
        "terminal_id": terminal_id,
        "request_id": request_id,
        "physical_count": payload["physical_count"],
        "captured_at": captured_at,
        "accepted_at": accepted_at,
    }


def read_snapshot(
    connection,
    *,
    terminal_id,
    now,
):

    transaction(connection)

    require(type(terminal_id) is int and terminal_id > 0)
    require(type(now) is int and now > 0)

    cursor = connection.execute(
        """
        SELECT *
        FROM wccr_terminal_scanner_inventory_v1
        WHERE terminal_id = ?
        """,
        (terminal_id,),
    )

    row = cursor.fetchone()

    if row is None:
        return None

    result = dict(
        zip(
            [column[0] for column in cursor.description],
            row,
        )
    )

    active_identity(
        connection,
        terminal_id,
        result["terminal_uid"],
        result["scanner_uid"],
        result["key_id"],
    )

    require(
        result["captured_at"]
        <= result["issued_at"]
        <= result["accepted_at"]
        <= now
    )

    ids = json.loads(result["inventory_json"])

    reconstructed = canonical_bytes({
        "physical_inventory": ids,
        "physical_count": result["physical_count"],
        "captured_at": result["captured_at"],
    })

    require(
        hashlib.sha256(reconstructed).hexdigest()
        == result["payload_sha256"]
    )

    result["physical_inventory"] = ids

    result["fresh"] = (
        now - result["captured_at"]
        <= MAX_SNAPSHOT_AGE
    )

    return result


def require_fresh_snapshot(
    connection,
    *,
    terminal_id,
    now,
):

    snapshot = read_snapshot(
        connection,
        terminal_id=terminal_id,
        now=now,
    )

    require(snapshot is not None)
    require(snapshot["fresh"] is True)

    return snapshot


class ScannerInventoryRuntime:

    def execute(self, conn, data):

        crypto.require(type(data) is dict)

        request = dict(data)

        crypto.require(
            request.get("action") == SIGNED_ACTION
        )

        issued_at = request["issued_at"]

        def operation(connection, context, signed_payload):

            crypto.require(connection is conn)

            try:

                return store_verified(
                    connection,
                    context=context,
                    signed_payload=signed_payload,
                    issued_at=issued_at,
                )

            except (
                ValueError,
                TypeError,
                KeyError,
                sqlite3.IntegrityError,
            ) as exc:

                raise crypto.SessionRejected(
                    "Scanner inventory rejected"
                ) from exc

        return GuardedTerminalSessionAuthorization(
            conn
        ).execute(
            **request,
            expected_action=SIGNED_ACTION,
            operation=operation,
        )
"""

ast.parse(module_source)

ok(True, "Runtime Python syntax")

staged = work / target.name
staged.write_bytes(module_source.encode("utf-8"))

spec = importlib.util.spec_from_file_location(
    "wccr_inventory_runtime_isolated",
    staged,
)

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

from services.terminal_scanner_inventory_payload_v1 import (
    canonical_bytes,
    SIGNED_ACTION,
)

guard_signature = inspect.signature(
    module.GuardedTerminalSessionAuthorization.execute
)

print("ACTUAL_GUARD_SIGNATURE:", guard_signature)

guard_signature.bind(
    object(),
    session_id="test",
    terminal_uid="test",
    scanner_uid="test",
    key_id="test",
    session_token="test",
    request_id="test",
    issued_at=1,
    action=SIGNED_ACTION,
    payload=b"test",
    signature_der=b"test",
    expected_action=SIGNED_ACTION,
    operation=lambda *args: None,
)

ok(True, "Actual Guarded Session contract compatible")

db = sqlite3.connect(":memory:")

db.execute("PRAGMA foreign_keys=ON")
db.execute("PRAGMA recursive_triggers=ON")

db.executescript("""
CREATE TABLE wccr_terminals_v1 (
    id INTEGER PRIMARY KEY,
    terminal_uid TEXT NOT NULL UNIQUE,
    scanner_uid TEXT NOT NULL UNIQUE,
    enabled INTEGER NOT NULL
);

CREATE TABLE wccr_terminal_device_keys_v1 (
    id INTEGER PRIMARY KEY,
    terminal_id INTEGER NOT NULL,
    key_id TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL,
    revoked_at INTEGER,
    FOREIGN KEY (terminal_id)
        REFERENCES wccr_terminals_v1(id)
);
""")

key1 = str(uuid.uuid4())
key2 = str(uuid.uuid4())

db.execute(
    "INSERT INTO wccr_terminals_v1 VALUES (1,?,?,1)",
    ("WCCR-TEST-01", "AA:BB:CC:DD:EE:01"),
)

db.execute(
    "INSERT INTO wccr_terminals_v1 VALUES (2,?,?,1)",
    ("WCCR-TEST-02", "AA:BB:CC:DD:EE:02"),
)

db.execute(
    "INSERT INTO wccr_terminal_device_keys_v1 VALUES (1,1,?,'active',NULL)",
    (key1,),
)

db.execute(
    "INSERT INTO wccr_terminal_device_keys_v1 VALUES (2,2,?,'active',NULL)",
    (key2,),
)

db.commit()

db.execute("BEGIN IMMEDIATE")
module.install(db)
db.commit()

ok(True, "Inventory schema installed in isolated SQLite")

now = 1800000000

def context(terminal_id=1, accepted_at=now):

    return {
        "terminal_id": terminal_id,
        "terminal_uid": "WCCR-TEST-0" + str(terminal_id),
        "scanner_uid": "AA:BB:CC:DD:EE:0" + str(terminal_id),
        "key_id": key1 if terminal_id == 1 else key2,
        "session_id": str(uuid.uuid4()),
        "request_id": str(uuid.uuid4()),
        "action": SIGNED_ACTION,
        "accepted_at": accepted_at,
    }

def payload(ids, captured_at=now):

    return canonical_bytes({
        "physical_inventory": ids,
        "physical_count": len(ids),
        "captured_at": captured_at,
    })

def store(ctx, ids, captured_at=now, issued_at=now):

    return module.store_verified(
        db,
        context=ctx,
        signed_payload=payload(ids, captured_at),
        issued_at=issued_at,
    )

def snapshot(terminal_id=1, at=now):

    return module.read_snapshot(
        db,
        terminal_id=terminal_id,
        now=at,
    )

def state():

    return db.execute(
        "SELECT * FROM " + module.TABLE +
        " ORDER BY terminal_id"
    ).fetchall()

def rejected(callback, message):

    before = state()

    try:
        callback()

    except (
        ValueError,
        TypeError,
        KeyError,
        sqlite3.IntegrityError,
    ):
        ok(True, message)

    else:
        raise AssertionError(
            "Unexpected acceptance: " + message
        )

    ok(
        state() == before,
        "Rejected operation preserved snapshots"
    )

db.execute("BEGIN IMMEDIATE")

ok(snapshot() is None, "Missing snapshot handled")

first_context = context()

result = store(first_context, [3,1,2])

ok(
    result["state"] == "accepted",
    "Verified inventory stored"
)

ok(
    snapshot()["physical_inventory"] == [1,2,3],
    "Canonical inventory persisted"
)

ok(
    snapshot()["physical_count"] == 3,
    "Physical count persisted"
)

ok(
    snapshot()["request_id"] == first_context["request_id"],
    "Request identity persisted"
)

ok(
    snapshot()["fresh"] is True,
    "Current snapshot marked fresh"
)

ok(
    snapshot(2) is None,
    "Cross-terminal isolation"
)

store(context(2), [9])

ok(
    snapshot(2)["physical_inventory"] == [9],
    "Independent terminal snapshot"
)

ok(
    snapshot()["physical_inventory"] == [1,2,3],
    "Original terminal snapshot unchanged"
)

rejected(
    lambda: store(first_context, [1,2,3]),
    "Duplicate request rejected"
)

rejected(
    lambda: store(
        dict(context(), key_id=key2),
        [1]
    ),
    "Cross-terminal key rejected"
)

rejected(
    lambda: store(
        dict(context(), scanner_uid="AA:BB:CC:DD:EE:99"),
        [1]
    ),
    "Wrong scanner rejected"
)

rejected(
    lambda: store(
        dict(context(), terminal_uid="WRONG"),
        [1]
    ),
    "Wrong terminal identity rejected"
)

rejected(
    lambda: store(
        dict(context(), action="MAINTENANCE_DISPATCH"),
        [1]
    ),
    "Wrong signed action rejected"
)

rejected(
    lambda: store(
        context(),
        [1],
        captured_at=now-31,
    ),
    "Expired capture rejected"
)

rejected(
    lambda: store(
        context(),
        [1],
        captured_at=now-1,
    ),
    "Older snapshot cannot replace current snapshot"
)

rejected(
    lambda: store(
        context(),
        [1],
        captured_at=now+1,
    ),
    "Future capture rejected"
)

ok(
    snapshot(at=now+30)["fresh"] is True,
    "Freshness boundary accepted"
)

ok(
    snapshot(at=now+31)["fresh"] is False,
    "Expired snapshot identified"
)

rejected(
    lambda: module.require_fresh_snapshot(
        db,
        terminal_id=1,
        now=now+31,
    ),
    "Expired snapshot cannot authorize maintenance"
)

db.execute(
    "UPDATE wccr_terminals_v1 SET enabled=0 WHERE id=1"
)

rejected(
    lambda: store(context(), [1]),
    "Disabled terminal rejected"
)

rejected(
    lambda: snapshot(),
    "Disabled terminal snapshot unavailable"
)

db.execute(
    "UPDATE wccr_terminals_v1 SET enabled=1 WHERE id=1"
)

db.execute(
    """
    UPDATE wccr_terminal_device_keys_v1
    SET status='revoked', revoked_at=?
    WHERE key_id=?
    """,
    (now, key1),
)

rejected(
    lambda: store(context(), [1]),
    "Revoked key rejected"
)

rejected(
    lambda: snapshot(),
    "Revoked key snapshot unavailable"
)

db.execute(
    """
    UPDATE wccr_terminal_device_keys_v1
    SET status='active', revoked_at=NULL
    WHERE key_id=?
    """,
    (key1,),
)

store(
    context(accepted_at=now+1),
    [],
    captured_at=now+1,
    issued_at=now+1,
)

ok(
    snapshot(at=now+1)["physical_inventory"] == [],
    "Empty inventory replaces previous inventory"
)

ok(
    snapshot(at=now+1)["physical_count"] == 0,
    "Empty inventory count persisted"
)

ok(
    len(state()) == 2,
    "Only latest snapshot retained per terminal"
)

db.commit()

before = state()

db.execute("BEGIN IMMEDIATE")

store(
    context(accepted_at=now+2),
    [7],
    captured_at=now+2,
    issued_at=now+2,
)

db.rollback()

ok(
    state() == before,
    "Snapshot rollback preserves previous committed state"
)

rejected(
    lambda: store(context(), [1]),
    "Write outside transaction rejected"
)

db.execute("BEGIN IMMEDIATE")

db.execute(
    """
    UPDATE wccr_terminal_scanner_inventory_v1
    SET inventory_json='[999]',
        request_id=?
    WHERE terminal_id=1
    """,
    (str(uuid.uuid4()),),
)

rejected(
    lambda: snapshot(at=now+1),
    "Stored payload digest mismatch detected"
)

db.rollback()

ok(
    db.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0] == "ok",
    "SQLite integrity verified"
)

ok(
    not db.execute(
        "PRAGMA foreign_key_check"
    ).fetchall(),
    "SQLite foreign keys verified"
)

db.close()

ok(
    all(
        sha(path) == digest
        for path, digest in protected.items()
    ),
    "All protected production files unchanged"
)

ok(not target.exists(), "Installation target remains absent")

temporary = target.with_name(
    target.name + ".wccr_inventory_runtime_tmp"
)

ok(not temporary.exists(), "Atomic installation path available")

installed = False

try:

    temporary.write_bytes(staged.read_bytes())

    ok(
        sha(temporary) == sha(staged),
        "Staged runtime verified"
    )

    os.replace(temporary, target)
    installed = True

    ok(
        sha(target) == sha(staged),
        "Installed runtime verified"
    )

    ast.parse(target.read_text(encoding="utf-8"))

    ok(True, "Installed Python syntax verified")

    ok(
        all(
            sha(path) == digest
            for path, digest in protected.items()
        ),
        "All protected files preserved after installation"
    )

except BaseException:

    if installed:
        target.unlink()

        if target.exists():
            raise RuntimeError("Rollback failed")

        print("ROLLBACK_VERIFIED=YES")

    raise

finally:

    if temporary.exists():
        temporary.unlink()

print()
print("=" * 76)
print("FINAL INSTALLATION RESULT")
print("=" * 76)

print("TARGET:", target)
print("SHA256:", sha(target))
print("PROTECTED_FILES:", len(protected))
print("CORE_TESTS_PASS=" + str(checks))

print("INVENTORY_RUNTIME_INSTALLED=YES")
print("ISOLATED_STORAGE_TEST=PASS")
print("SNAPSHOT_FRESHNESS_TEST=PASS")
print("TERMINAL_ISOLATION_TEST=PASS")
print("TRANSACTION_ROLLBACK_TEST=PASS")
print("GUARDED_RUNTIME_CONTRACT_TEST=PASS")
print("REAL_SIGNED_INVENTORY_INTEGRATION=PENDING")
print("PRODUCTION_MIGRATION_APPLIED=NO")
print("PRODUCTION_DATABASE_WRITES=0")
print("SCANNER_COMMANDS_SENT=0")
print("INVENTORY_HTTP_ROUTE_REGISTERED=NO")
print("LIVE_DELETE_ENABLED=NO")