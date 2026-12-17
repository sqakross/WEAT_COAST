import ast
import sys
import uuid
import sqlite3
import importlib.util

from pathlib import Path
from unittest.mock import patch

root = Path(sys.argv[1])
candidate = Path(sys.argv[2])
backup = Path(sys.argv[3])

sys.path.insert(0, str(root))

from services import terminal_employee_delete_intent_v1 as deletion

source = candidate.read_text(encoding="utf-8-sig")
original = backup.read_text(encoding="utf-8-sig")

ast.parse(source)

assert source.startswith(original.rstrip())

print("PASS: Existing Register implementation preserved")
print("PASS: Candidate Python syntax")

spec = importlib.util.spec_from_file_location(
    "wccr_delete_candidate",
    candidate,
)

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def check(condition, label):

    if not condition:
        raise AssertionError(label)

    print("PASS:", label, flush=True)


def denied(callback, label):

    try:
        callback()

    except (PermissionError, ValueError):

        print("PASS:", label)
        return

    raise AssertionError(label)


db = sqlite3.connect(":memory:")

db.execute("PRAGMA foreign_keys=ON")
db.execute("PRAGMA recursive_triggers=ON")

db.executescript("""
CREATE TABLE "user" (
    id INTEGER PRIMARY KEY,
    username TEXT NOT NULL,
    role TEXT NOT NULL,
    employee_time_tracking_enabled INTEGER NOT NULL
);

CREATE TABLE wccr_terminals_v1 (
    id INTEGER PRIMARY KEY,
    enabled INTEGER NOT NULL
);

CREATE TABLE wccr_terminal_fingerprint_v1 (
    id INTEGER PRIMARY KEY,
    terminal_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    finger_slot INTEGER NOT NULL,
    fingerprint_id INTEGER NOT NULL,
    state TEXT NOT NULL,
    verified_at TEXT
);

CREATE TABLE wccr_terminal_maintenance_approval_v1 (
    terminal_id INTEGER NOT NULL,
    state TEXT NOT NULL
);

CREATE TABLE wccr_terminal_enrollment_intent_v1 (
    terminal_id INTEGER NOT NULL,
    state TEXT NOT NULL
);

CREATE TABLE wccr_terminal_inventory_request_v1 (
    request_id TEXT PRIMARY KEY,
    terminal_id INTEGER NOT NULL,
    actor_id INTEGER NOT NULL,
    created_at INTEGER NOT NULL
);
""")

db.execute("BEGIN")

deletion.install_schema(db)

db.executemany(
    'INSERT INTO "user" VALUES (?,?,?,?)',
    [
        (101, "ADMIN", "admin", 1),
        (102, "DELEGATED", "user", 1),
        (201, "ALPHA", "user", 1),
        (202, "BETA", "user", 1),
        (203, "TECH", "technician", 1),
    ],
)

db.executemany(
    "INSERT INTO wccr_terminals_v1 VALUES (?,?)",
    [(1, 1), (2, 1)],
)

db.executemany(
    """
    INSERT INTO wccr_terminal_fingerprint_v1
    VALUES (?,?,?,?,?,?,?)
    """,
    [
        (11, 1, 201, 1, 21, "active", "verified"),
        (12, 1, 201, 2, 22, "active", "verified"),
        (13, 2, 202, 1, 31, "active", "verified"),
    ],
)

db.commit()

context = {
    "terminal_id": 1,
    "terminal_uid": "TEST-TERMINAL",
    "scanner_uid": "02:00:00:00:00:01",
    "key_id": str(uuid.uuid4()),
    "session_id": str(uuid.uuid4()),
}

actor = [102]
session_valid = [True]
maintenance_allowed = [True]

permissions = {
    "terminal_admin_access",
    "revoke",
}

allowed_users = {201, 202}

active_users = {101, 102, 201, 202, 203}


class SessionFixture:

    def authorize(
        self,
        connection,
        *,
        context,
        session_token,
        account_active,
        activity,
    ):

        assert connection is db
        assert connection.in_transaction
        assert activity is False

        if (
            not session_valid[0]
            or session_token != "TEST-TOKEN"
        ):

            raise module.AdminIdentityRejected(
                "Invalid session"
            )

        return {
            "user_id": actor[0],
            "terminal_id": context["terminal_id"],
        }


class BridgeFixture:

    def __init__(
        self,
        connection,
        *,
        authenticated_actor_id,
        account_active,
        permission_registered,
        runtime_enabled,
    ):

        assert connection is db
        self.actor_id = authenticated_actor_id

    def __call__(
        self,
        actor_id,
        action,
        terminal_id,
        user_id,
    ):

        if actor_id != self.actor_id:
            return False

        if action not in permissions:
            return False

        if action == "terminal_admin_access":
            return True

        return (
            terminal_id == 1
            and user_id in allowed_users
        )


def maintenance_authorization(connection, actor_id):

    assert connection is db

    def authorize(actual_actor, terminal_id, action):

        return (
            maintenance_allowed[0]
            and actual_actor == actor_id
            and terminal_id == 1
            and action == "delete_one"
        )

    return authorize


def inventory_pending(
    connection,
    *,
    terminal_id,
    now,
):

    return connection.execute(
        """
        SELECT request_id
        FROM wccr_terminal_inventory_request_v1
        WHERE terminal_id=?
        LIMIT 1
        """,
        (terminal_id,),
    ).fetchone()


def inventory_request(
    connection,
    *,
    terminal_id,
    actor_id,
    now,
):

    request_id = str(uuid.uuid4())

    connection.execute(
        """
        INSERT INTO
        wccr_terminal_inventory_request_v1
        VALUES (?,?,?,?)
        """,
        (
            request_id,
            terminal_id,
            actor_id,
            now,
        ),
    )

    return {
        "request_id": request_id,
        "actor_id": actor_id,
        "created_at": now,
    }


def remove(
    uid=201,
    slot=1,
    token="TEST-TOKEN",
):

    return module.delete_fingerprint(
        db,
        context=context,
        session_token=token,
        user_id=uid,
        finger_slot=slot,
        account_active=lambda uid: (
            uid in active_users
        ),
        sessions=SessionFixture(),
    )


def count(table):

    return db.execute(
        "SELECT COUNT(*) FROM " + table
    ).fetchone()[0]


def no_requests():

    return (
        count(deletion.TABLE) == 0
        and count(
            "wccr_terminal_inventory_request_v1"
        ) == 0
    )


def fingerprints():

    return db.execute("""
        SELECT *
        FROM wccr_terminal_fingerprint_v1
        ORDER BY id
    """).fetchall()


with patch.object(
    module,
    "TerminalErpBridge",
    BridgeFixture,
), patch.object(
    deletion,
    "authorization",
    maintenance_authorization,
), patch.object(
    deletion,
    "pending",
    inventory_pending,
), patch.object(
    deletion,
    "request_inventory",
    inventory_request,
):

    db.execute("BEGIN")

    before = fingerprints()

    denied(
        lambda: remove(slot=3),
        "Invalid slot rejected",
    )

    denied(
        lambda: remove(slot=True),
        "Boolean slot rejected",
    )

    denied(
        lambda: remove(uid=True),
        "Boolean employee ID rejected",
    )

    denied(
        lambda: remove(token="INVALID"),
        "Invalid administration token rejected",
    )

    session_valid[0] = False

    denied(
        remove,
        "Expired administration session rejected",
    )

    session_valid[0] = True

    permissions.remove("terminal_admin_access")

    denied(
        remove,
        "Administration permission required",
    )

    permissions.add("terminal_admin_access")

    permissions.remove("revoke")

    denied(
        remove,
        "Employee revocation permission required",
    )

    permissions.add("revoke")

    maintenance_allowed[0] = False

    denied(
        remove,
        "Existing maintenance authorization preserved",
    )

    maintenance_allowed[0] = True

    allowed_users.remove(201)

    denied(
        remove,
        "Employee scope enforced",
    )

    allowed_users.add(201)

    denied(
        lambda: remove(uid=202),
        "Foreign terminal fingerprint rejected",
    )

    denied(
        lambda: remove(uid=203),
        "Ineligible employee rejected",
    )

    check(
        no_requests(),
        "Denied requests create no delete or inventory intent",
    )

    result = remove(slot=2)

    check(
        result["state"] == "waiting_inventory",
        "Actual delete intent queued",
    )

    intent = deletion.get_intent(
        db,
        result["intent_id"],
    )

    check(
        (
            intent["actor_id"],
            intent["terminal_id"],
            intent["user_id"],
            intent["finger_slot"],
            intent["binding_id"],
            intent["target_id"],
        ) == (102, 1, 201, 2, 12, 22),
        "Exact delegated actor and selected binding persisted",
    )

    check(
        count(
            "wccr_terminal_inventory_request_v1"
        ) == 1,
        "Fresh inventory request created",
    )

    check(
        fingerprints() == before,
        "No fingerprint revoked before physical confirmation",
    )

    check(
        "target_id" not in result
        and "binding_id" not in result,
        "Internal scanner identifiers not exposed",
    )

    denied(
        lambda: remove(slot=1),
        "Concurrent deletion rejected",
    )

    check(
        count(deletion.TABLE) == 1,
        "Only one pending delete intent",
    )

    check(
        db.in_transaction,
        "Outer transaction remains active",
    )

    db.rollback()

    check(
        no_requests(),
        "Outer rollback removes delete and inventory requests",
    )

    check(
        fingerprints() == before,
        "Rollback preserves both employee fingerprints",
    )

    db.execute("BEGIN")

    db.execute("""
        INSERT INTO wccr_terminal_enrollment_intent_v1
        VALUES (1, 'reserved')
    """)

    denied(
        remove,
        "Active enrollment blocks deletion",
    )

    db.rollback()

    db.execute("BEGIN")

    db.execute("""
        INSERT INTO wccr_terminal_maintenance_approval_v1
        VALUES (1, 'dispatched')
    """)

    denied(
        remove,
        "Active maintenance blocks deletion",
    )

    db.rollback()

    db.execute("BEGIN")

    db.execute("""
        UPDATE wccr_terminal_fingerprint_v1
        SET verified_at=NULL
        WHERE id=11
    """)

    denied(
        remove,
        "Unverified fingerprint rejected",
    )

    db.rollback()

    db.execute("BEGIN")

    db.execute("""
        UPDATE wccr_terminal_fingerprint_v1
        SET state='recovery_required'
        WHERE id=12
    """)

    denied(
        remove,
        "Recovery state blocks employee deletion",
    )

    db.rollback()

    db.execute("BEGIN")

    db.execute("""
        UPDATE wccr_terminals_v1
        SET enabled=0
        WHERE id=1
    """)

    denied(
        remove,
        "Disabled terminal rejected",
    )

    db.rollback()

    db.execute("BEGIN")

    real_queue = module.queue_delete

    def invalid_result(*args, **kwargs):

        result = real_queue(*args, **kwargs)
        result["binding_id"] = 999
        return result

    with patch.object(
        module,
        "queue_delete",
        invalid_result,
    ):

        denied(
            remove,
            "Unexpected queue identity rejected",
        )

    check(
        no_requests(),
        "Invalid queue result rolls back all writes",
    )

    db.rollback()

    db.execute("BEGIN")

    result = remove(slot=1)

    db.commit()

    check(
        count(deletion.TABLE) == 1,
        "Authorized intent persists after commit",
    )

    check(
        fingerprints() == before,
        "Commit does not directly revoke fingerprint",
    )

check(
    db.execute("PRAGMA integrity_check").fetchone()[0]
    == "ok",
    "SQLite integrity",
)

check(
    db.execute("PRAGMA foreign_key_check").fetchall()
    == [],
    "SQLite foreign keys",
)

db.close()

print("=" * 76)
print("DELETE INTENT SERVICE: ACTUAL")
print("DELETE INTENT SCHEMA: ACTUAL")
print("SQLITE COMMIT AND ROLLBACK: ACTUAL")
print("FINGERPRINT SLOT PROJECTION: ACTUAL")
print("AUTHORIZATION: CONTROLLED FIXTURE")
print("INVENTORY REQUEST ADAPTER: CONTROLLED FIXTURE")
print("PHYSICAL SCANNER COMMANDS: NOT EXECUTED")
print("DATABASE: ISOLATED MEMORY ONLY")
print("CORE DELETE INTENT TESTS: PASS")
print("=" * 76)