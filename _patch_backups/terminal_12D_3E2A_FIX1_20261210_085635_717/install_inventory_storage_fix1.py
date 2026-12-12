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

module_source = '\nimport hashlib\nimport json\nimport sqlite3\n\nfrom services import terminal_session_crypto_v1 as crypto\n\nfrom services.terminal_session_runtime_guard_v1 import (\n    GuardedTerminalSessionAuthorization,\n)\n\nfrom services.terminal_scanner_inventory_payload_v1 import (\n    SIGNED_ACTION,\n    canonical_bytes,\n    decode_signed,\n    validate_freshness,\n)\n\nTABLE = "wccr_terminal_scanner_inventory_v1"\n\nMAX_SNAPSHOT_AGE = 30\n\nSCHEMA = \'\'\'\nCREATE TABLE wccr_terminal_scanner_inventory_v1 (\n    terminal_id INTEGER PRIMARY KEY,\n    terminal_uid TEXT NOT NULL,\n    scanner_uid TEXT NOT NULL,\n    key_id TEXT NOT NULL,\n    session_id TEXT NOT NULL,\n    request_id TEXT NOT NULL UNIQUE,\n    captured_at INTEGER NOT NULL,\n    issued_at INTEGER NOT NULL,\n    accepted_at INTEGER NOT NULL,\n    physical_count INTEGER NOT NULL,\n    inventory_json TEXT NOT NULL,\n    payload_sha256 TEXT NOT NULL,\n\n    CHECK (terminal_id > 0),\n    CHECK (captured_at > 0),\n    CHECK (captured_at <= issued_at),\n    CHECK (issued_at <= accepted_at),\n    CHECK (accepted_at - captured_at <= 30),\n    CHECK (physical_count BETWEEN 0 AND 256),\n    CHECK (length(payload_sha256) = 64),\n\n    FOREIGN KEY (terminal_id)\n        REFERENCES wccr_terminals_v1(id),\n\n    FOREIGN KEY (key_id)\n        REFERENCES wccr_terminal_device_keys_v1(key_id)\n)\n\'\'\'\n\nUPDATE_GUARD = \'\'\'\nCREATE TRIGGER wccr_scanner_inventory_update_guard_v1\nBEFORE UPDATE ON wccr_terminal_scanner_inventory_v1\nBEGIN\n    SELECT CASE WHEN\n        NEW.terminal_id != OLD.terminal_id\n        OR NEW.accepted_at < OLD.accepted_at\n        OR NEW.captured_at < OLD.captured_at\n        OR NEW.request_id = OLD.request_id\n    THEN RAISE(ABORT, \'Invalid inventory replacement\')\n    END;\nEND\n\'\'\'\n\nSTATEMENTS = (\n    SCHEMA,\n    UPDATE_GUARD,\n)\n\n\ndef require(condition):\n    if not condition:\n        raise ValueError("Scanner inventory rejected")\n\n\ndef transaction(connection):\n\n    require(isinstance(connection, sqlite3.Connection))\n    require(connection.in_transaction)\n\n    require(\n        connection.execute(\n            "PRAGMA foreign_keys"\n        ).fetchone()[0] == 1\n    )\n\n\ndef install(connection):\n\n    transaction(connection)\n\n    for statement in STATEMENTS:\n        connection.execute(statement)\n\n\ndef active_identity(\n    connection,\n    terminal_id,\n    terminal_uid,\n    scanner_uid,\n    key_id,\n):\n\n    rows = connection.execute(\n        """\n        SELECT t.id\n        FROM wccr_terminals_v1 AS t\n        JOIN wccr_terminal_device_keys_v1 AS k\n          ON k.terminal_id = t.id\n        WHERE t.id = ?\n          AND t.terminal_uid = ?\n          AND t.scanner_uid = ?\n          AND t.enabled = 1\n          AND k.key_id = ?\n          AND k.status = \'active\'\n          AND k.revoked_at IS NULL\n        """,\n        (\n            terminal_id,\n            terminal_uid,\n            scanner_uid,\n            key_id,\n        ),\n    ).fetchall()\n\n    require(len(rows) == 1)\n\n\ndef store_verified(\n    connection,\n    *,\n    context,\n    signed_payload,\n    issued_at,\n):\n\n    transaction(connection)\n\n    require(type(context) is dict)\n    require(context.get("action") == SIGNED_ACTION)\n\n    terminal_id = context["terminal_id"]\n    terminal_uid = context["terminal_uid"]\n    scanner_uid = context["scanner_uid"]\n    key_id = context["key_id"]\n    session_id = context["session_id"]\n    request_id = context["request_id"]\n    accepted_at = context["accepted_at"]\n\n    require(type(terminal_id) is int and terminal_id > 0)\n\n    for value in (\n        terminal_uid,\n        scanner_uid,\n        key_id,\n        session_id,\n        request_id,\n    ):\n        require(\n            type(value) is str\n            and 0 < len(value) <= 256\n        )\n\n    payload = validate_freshness(\n        decode_signed(signed_payload),\n        issued_at=issued_at,\n        accepted_at=accepted_at,\n    )\n\n    active_identity(\n        connection,\n        terminal_id,\n        terminal_uid,\n        scanner_uid,\n        key_id,\n    )\n\n    captured_at = payload["captured_at"]\n\n    previous = connection.execute(\n        """\n        SELECT captured_at, accepted_at, request_id\n        FROM wccr_terminal_scanner_inventory_v1\n        WHERE terminal_id = ?\n        """,\n        (terminal_id,),\n    ).fetchone()\n\n    if previous is not None:\n\n        require(captured_at >= previous[0])\n        require(accepted_at >= previous[1])\n        require(request_id != previous[2])\n\n    inventory_json = json.dumps(\n        payload["physical_inventory"],\n        separators=(",", ":"),\n        ensure_ascii=True,\n    )\n\n    digest = hashlib.sha256(\n        signed_payload\n    ).hexdigest()\n\n    connection.execute(\n        """\n        INSERT INTO wccr_terminal_scanner_inventory_v1 (\n            terminal_id,\n            terminal_uid,\n            scanner_uid,\n            key_id,\n            session_id,\n            request_id,\n            captured_at,\n            issued_at,\n            accepted_at,\n            physical_count,\n            inventory_json,\n            payload_sha256\n        )\n        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)\n\n        ON CONFLICT(terminal_id) DO UPDATE SET\n            terminal_uid = excluded.terminal_uid,\n            scanner_uid = excluded.scanner_uid,\n            key_id = excluded.key_id,\n            session_id = excluded.session_id,\n            request_id = excluded.request_id,\n            captured_at = excluded.captured_at,\n            issued_at = excluded.issued_at,\n            accepted_at = excluded.accepted_at,\n            physical_count = excluded.physical_count,\n            inventory_json = excluded.inventory_json,\n            payload_sha256 = excluded.payload_sha256\n        """,\n        (\n            terminal_id,\n            terminal_uid,\n            scanner_uid,\n            key_id,\n            session_id,\n            request_id,\n            captured_at,\n            issued_at,\n            accepted_at,\n            payload["physical_count"],\n            inventory_json,\n            digest,\n        ),\n    )\n\n    return {\n        "state": "accepted",\n        "terminal_id": terminal_id,\n        "request_id": request_id,\n        "physical_count": payload["physical_count"],\n        "captured_at": captured_at,\n        "accepted_at": accepted_at,\n    }\n\n\ndef read_snapshot(\n    connection,\n    *,\n    terminal_id,\n    now,\n):\n\n    transaction(connection)\n\n    require(type(terminal_id) is int and terminal_id > 0)\n    require(type(now) is int and now > 0)\n\n    cursor = connection.execute(\n        """\n        SELECT *\n        FROM wccr_terminal_scanner_inventory_v1\n        WHERE terminal_id = ?\n        """,\n        (terminal_id,),\n    )\n\n    row = cursor.fetchone()\n\n    if row is None:\n        return None\n\n    result = dict(\n        zip(\n            [column[0] for column in cursor.description],\n            row,\n        )\n    )\n\n    active_identity(\n        connection,\n        terminal_id,\n        result["terminal_uid"],\n        result["scanner_uid"],\n        result["key_id"],\n    )\n\n    require(\n        result["captured_at"]\n        <= result["issued_at"]\n        <= result["accepted_at"]\n        <= now\n    )\n\n    ids = json.loads(result["inventory_json"])\n\n    reconstructed = canonical_bytes({\n        "physical_inventory": ids,\n        "physical_count": result["physical_count"],\n        "captured_at": result["captured_at"],\n    })\n\n    require(\n        hashlib.sha256(reconstructed).hexdigest()\n        == result["payload_sha256"]\n    )\n\n    result["physical_inventory"] = ids\n\n    result["fresh"] = (\n        now - result["captured_at"]\n        <= MAX_SNAPSHOT_AGE\n    )\n\n    return result\n\n\ndef require_fresh_snapshot(\n    connection,\n    *,\n    terminal_id,\n    now,\n):\n\n    snapshot = read_snapshot(\n        connection,\n        terminal_id=terminal_id,\n        now=now,\n    )\n\n    require(snapshot is not None)\n    require(snapshot["fresh"] is True)\n\n    return snapshot\n\n\nclass ScannerInventoryRuntime:\n\n    def execute(self, conn, data):\n\n        crypto.require(type(data) is dict)\n\n        request = dict(data)\n\n        crypto.require(\n            request.get("action") == SIGNED_ACTION\n        )\n\n        issued_at = request["issued_at"]\n\n        def operation(connection, context, signed_payload):\n\n            crypto.require(connection is conn)\n\n            try:\n\n                return store_verified(\n                    connection,\n                    context=context,\n                    signed_payload=signed_payload,\n                    issued_at=issued_at,\n                )\n\n            except (\n                ValueError,\n                TypeError,\n                KeyError,\n                sqlite3.IntegrityError,\n            ) as exc:\n\n                raise crypto.SessionRejected(\n                    "Scanner inventory rejected"\n                ) from exc\n\n        return GuardedTerminalSessionAuthorization(\n            conn\n        ).execute(\n            **request,\n            expected_action=SIGNED_ACTION,\n            operation=operation,\n        )\n'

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