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

print("PASS: Register and Delete implementations preserved")
print("PASS: Candidate Python syntax")

spec = importlib.util.spec_from_file_location(
    "wccr_replacement_candidate",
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

        print("PASS:", label, flush=True)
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

CREATE TABLE wccr_terminal_employee_policy_v1 (
    user_id INTEGER PRIMARY KEY,
    enabled INTEGER NOT NULL,
    enrollment_allowed INTEGER NOT NULL,
    replacement_allowed INTEGER NOT NULL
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
        (101, "DELEGATED", "user", 1),
        (201, "ALPHA", "user", 1),
        (202, "BETA", "user", 1),
    ],
)

db.executemany(
    "INSERT INTO wccr_terminals_v1 VALUES (?,?)",
    [(1, 1), (2, 1)],
)

db.executemany(
    """
    INSERT INTO wccr_terminal_employee_policy_v1
    VALUES (?,?,?,?)
    """,
    [
        (201, 1, 1, 1),
        (202, 1, 1, 1),
    ],
)

db.executemany(
    """
    INSERT INTO wccr_terminal_fingerprint_v1
    VALUES (?,?,?,?,?,?,?)
    """,
    [
        (11, 1, 201, 1, 21, "active", "verified"),
        (12, 1, 201, 2, 22, "active", "verified"),
        (13, 1, 202, 1, 31, "active", "verified"),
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

permissions = {
    "terminal_admin_access",
    "enroll",
    "replace",
    "revoke",
}

session_valid = [True]
maintenance_allowed = [True]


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
            "user_id": 101,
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
        assert authenticated_actor_id == 101

    def __call__(
        self,
        actor_id,
        action,
        terminal_id,
        user_id,
    ):

        if actor_id != 101:
            return False

        if action not in permissions:
            return False

        if action == "terminal_admin_access":
            return True

        return (
            terminal_id == 1
            and user_id in (201, 202)
        )


def maintenance_authorization(connection, actor_id):

    assert connection is db

    def authorize(actual_actor, terminal_id, action):

        return (
            maintenance_allowed[0]
            and actual_actor == actor_id == 101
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


def replace(
    uid=201,
    slot=1,
    token="TEST-TOKEN",
):

    return module.reregister_fingerprint(
        db,
        context=context,
        session_token=token,
        user_id=uid,
        finger_slot=slot,
        account_active=lambda uid: (
            uid in (101, 201, 202)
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
        and count(
            "wccr_terminal_enrollment_intent_v1"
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
        lambda: replace(slot=3),
        "Third slot rejected",
    )

    denied(
        lambda: replace(slot=True),
        "Boolean slot rejected",
    )

    denied(
        lambda: replace(token="INVALID"),
        "Invalid administration token rejected",
    )

    session_valid[0] = False

    denied(
        replace,
        "Expired administration session rejected",
    )

    session_valid[0] = True

    for permission in (
        "terminal_admin_access",
        "enroll",
        "replace",
        "revoke",
    ):

        permissions.remove(permission)

        denied(
            replace,
            "Required permission enforced: " + permission,
        )

        permissions.add(permission)

    maintenance_allowed[0] = False

    denied(
        replace,
        "Existing maintenance authorization enforced",
    )

    maintenance_allowed[0] = True

    denied(
        lambda: replace(uid=202, slot=2),
        "Empty slot cannot be replaced",
    )

    for field in (
        "enabled",
        "enrollment_allowed",
        "replacement_allowed",
    ):

        db.execute(
            "UPDATE wccr_terminal_employee_policy_v1 "
            "SET " + field + "=0 WHERE user_id=201"
        )

        denied(
            replace,
            "Employee policy enforced: " + field,
        )

        db.execute(
            "UPDATE wccr_terminal_employee_policy_v1 "
            "SET " + field + "=1 WHERE user_id=201"
        )

    check(
        no_requests(),
        "Denied replacements create no requests",
    )

    result = replace(slot=2)

    check(
        result["operation"] == "reregister"
        and result["state"] == "waiting_inventory",
        "Replacement delete intent queued",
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
        ) == (101, 1, 201, 2, 12, 22),
        "Exact replacement identity persisted",
    )

    check(
        intent["reason"] == module.REPLACEMENT_REASON,
        "Replacement marker persisted",
    )

    check(
        fingerprints() == before,
        "Existing fingerprints remain unchanged",
    )

    check(
        count(
            "wccr_terminal_enrollment_intent_v1"
        ) == 0,
        "No premature enrollment intent",
    )

    denied(
        replace,
        "Concurrent replacement rejected",
    )

    check(
        count(deletion.TABLE) == 1,
        "Only one replacement delete intent",
    )

    db.rollback()

    check(
        no_requests(),
        "Outer rollback removes replacement requests",
    )

    db.execute("BEGIN")

    db.execute("""
        INSERT INTO wccr_terminal_fingerprint_v1
        VALUES (14,2,201,1,41,'active','verified')
    """)

    denied(
        replace,
        "Conflicting foreign terminal slot rejected",
    )

    db.rollback()

    db.execute("BEGIN")

    db.execute("""
        UPDATE wccr_terminal_fingerprint_v1
        SET state='recovery_required'
        WHERE id=13
    """)

    denied(
        replace,
        "Unfinished terminal enrollment blocks replacement",
    )

    db.rollback()

    db.execute("BEGIN")

    db.execute("""
        UPDATE wccr_terminal_fingerprint_v1
        SET verified_at=NULL
        WHERE id=11
    """)

    denied(
        replace,
        "Unverified fingerprint rejected",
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
            replace,
            "Unexpected delete identity rejected",
        )

    check(
        no_requests(),
        "Invalid result rolls back all replacement writes",
    )

    db.rollback()

    db.execute("BEGIN")

    result = replace(slot=1)

    db.commit()

    check(
        count(deletion.TABLE) == 1,
        "Replacement request persists after commit",
    )

    check(
        fingerprints() == before,
        "Commit does not revoke old fingerprint",
    )

    check(
        count(
            "wccr_terminal_enrollment_intent_v1"
        ) == 0,
        "Enrollment waits for physical deletion",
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
print("REPLACEMENT MARKER: PERSISTED")
print("SQLITE COMMIT AND ROLLBACK: ACTUAL")
print("AUTHORIZATION: CONTROLLED FIXTURE")
print("INVENTORY REQUEST: CONTROLLED FIXTURE")
print("PHYSICAL SCANNER: NOT EXECUTED")
print("AUTOMATIC REPLACEMENT CONTINUATION: PENDING")
print("DATABASE: ISOLATED MEMORY ONLY")
print("CORE REPLACEMENT REQUEST TESTS: PASS")
print("=" * 76)