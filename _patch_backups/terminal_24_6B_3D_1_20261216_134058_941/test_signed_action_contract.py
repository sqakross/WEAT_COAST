import ast
import sys
import uuid
import sqlite3
import inspect
import importlib.util

from pathlib import Path
from unittest.mock import patch

root = Path(sys.argv[1])
candidate = Path(sys.argv[2])

sys.path.insert(0, str(root))

ast.parse(candidate.read_text(encoding="utf-8-sig"))

spec = importlib.util.spec_from_file_location(
    "wccr_continuation_candidate",
    candidate,
)

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

from services.terminal_enrollment_intent_v1 import (
    install_schema as install_enrollment_schema,
)


def check(condition, label):

    if not condition:
        raise AssertionError(label)

    print("PASS:", label, flush=True)


def denied(callback, label):

    try:
        callback()

    except (PermissionError, ValueError, RuntimeError):

        print("PASS:", label, flush=True)
        return

    raise AssertionError(label)


check(True, "Candidate syntax and imports")

print(
    "MAINTENANCE CONTEXT SIGNATURE:",
    inspect.signature(module.match_context),
)

print(
    "MAINTENANCE LOAD SIGNATURE:",
    inspect.signature(module.load_approval),
)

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
    verified_at TEXT,
    revoked_at TEXT
);
""")

db.execute(
    f"""
    CREATE TABLE {module.DELETE_TABLE} (
        intent_id TEXT PRIMARY KEY,
        approval_id TEXT,
        state TEXT,
        reason TEXT
    )
    """
)

db.execute(
    f"""
    CREATE TABLE {module.APPROVAL_TABLE} (
        approval_id TEXT PRIMARY KEY,
        terminal_id INTEGER,
        state TEXT
    )
    """
)

db.commit()

db.execute("BEGIN")

module.install_schema(db)
install_enrollment_schema(db)

db.executemany(
    'INSERT INTO "user" VALUES (?,?,?,?)',
    [
        (101, "DELEGATED", "user", 1),
        (201, "ALPHA", "user", 1),
    ],
)

db.execute(
    "INSERT INTO wccr_terminals_v1 VALUES (1,1)"
)

db.execute("""
    INSERT INTO wccr_terminal_employee_policy_v1
    VALUES (201,1,1,1)
""")

db.executemany(
    """
    INSERT INTO wccr_terminal_fingerprint_v1
    VALUES (?,?,?,?,?,?,?,?)
    """,
    [
        (11,1,201,1,21,"active","verified",None),
        (12,1,201,2,22,"revoked","verified","revoked"),
    ],
)

approval_id = str(uuid.uuid4())
delete_id = str(uuid.uuid4())

db.execute(
    f"""
    INSERT INTO {module.DELETE_TABLE}
    VALUES (?,?,'approved',?)
    """,
    (
        delete_id,
        approval_id,
        module.REPLACEMENT_REASON,
    ),
)

db.execute(
    f"""
    INSERT INTO {module.APPROVAL_TABLE}
    VALUES (?,1,'completed')
    """,
    (approval_id,),
)

db.commit()

now = 1800000000

context = {
    "terminal_id": 1,
    "terminal_uid": "TEST-TERMINAL",
    "scanner_uid": "02:00:00:00:00:01",
    "key_id": str(uuid.uuid4()),
    "session_id": str(uuid.uuid4()),
    "action": "MAINTENANCE_CONFIRM",
    "accepted_at": now,
}

intent = {
    "intent_id": delete_id,
    "approval_id": approval_id,
    "actor_id": 101,
    "terminal_id": 1,
    "user_id": 201,
    "finger_slot": 2,
    "binding_id": 12,
    "target_id": 22,
    "binding_verified_at": "verified",
    "state": "approved",
    "reason": module.REPLACEMENT_REASON,
}

approval = {
    "approval_id": approval_id,
    "actor_id": 101,
    "terminal_id": 1,
    "action": "delete_one",
    "target_id": 22,
    "state": "completed",
    "created_at": now - 30,
    "completed_at": now - 1,
    "scanner_uid": context["scanner_uid"],
    "key_id": context["key_id"],
}

employee = {
    "approval_id": approval_id,
    "terminal_id": 1,
    "user_id": 201,
    "finger_slot": 2,
    "fingerprint_id": 22,
    "binding_id": 12,
    "binding_verified_at": "verified",
    "created_at": now - 30,
}

permissions = {
    "terminal_admin_access",
    "enroll",
    "replace",
    "revoke",
}

active_users = {101, 201}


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

        return (
            actor_id == 101
            and action in permissions
            and (
                action == "terminal_admin_access"
                or (
                    terminal_id == 1
                    and user_id == 201
                )
            )
        )


def resume(ctx=None, timestamp=None):

    return module.continue_replacement(
        db,
        context=context if ctx is None else ctx,
        approval_id=approval_id,
        account_active=lambda uid: uid in active_users,
        now=now if timestamp is None else timestamp,
    )


def count(table):

    return db.execute(
        "SELECT COUNT(*) FROM " + table
    ).fetchone()[0]


def no_enrollment():

    return (
        count(module.TABLE) == 0
        and count(
            "wccr_terminal_enrollment_intent_v1"
        ) == 0
    )


with patch.object(
    module,
    "get_intent",
    lambda connection, iid: dict(intent),
), patch.object(
    module,
    "load_approval",
    lambda connection, aid: dict(approval),
), patch.object(
    module,
    "load_employee_identity",
    lambda connection, aid: dict(employee),
), patch.object(
    module,
    "TerminalErpBridge",
    BridgeFixture,
), patch.object(
    module,
    "require_delete_authorized",
    lambda connection, actor_id, terminal_id: None,
):

    db.execute("BEGIN")

    db.execute(
        f"""
        UPDATE {module.DELETE_TABLE}
        SET reason='Ordinary deletion'
        """
    )

    check(
        resume()["state"] == "not_replacement",
        "Ordinary deletion never creates enrollment",
    )

    db.rollback()

    db.execute("BEGIN")

    for state in (
        "approved",
        "dispatched",
        "recovery_required",
    ):

        approval["state"] = state

        check(
            resume()["state"] == "waiting_for_deletion",
            "Incomplete deletion blocked: " + state,
        )

    approval["state"] = "completed"

    denied(
        lambda: resume(
            ctx=dict(context, terminal_id=2)
        ),
        "Foreign terminal rejected",
    )

    denied(
        lambda: resume(timestamp=now + 301),
        "Stale continuation rejected",
    )

    # WCCR REAL MAINTENANCE CONTEXT TESTS

    from services.terminal_maintenance_approval_v1 import (
        match_context as actual_match_context,
    )

    check(
        module.match_context is actual_match_context,
        "Actual maintenance context validator active",
    )

    for field, value in (
        ("scanner_uid", "02:00:00:00:00:99"),
        ("key_id", str(uuid.uuid4())),
        ("terminal_id", 2),
        ("terminal_id", True),
        ("action", "MAINTENANCE_DISPATCH"),
        ("action", "MAINTENANCE_COMPLETE"),
        ("action", "ADMIN_COMPLETE"),
        ("accepted_at", None),
        ("accepted_at", now - 31),
        ("accepted_at", now + 6),
    ):

        changed = dict(context)
        changed[field] = value

        denied(
            lambda: resume(ctx=changed),
            "Invalid verified context rejected: "
            + field + "=" + str(value),
        )

    for field in (
        "scanner_uid",
        "key_id",
        "action",
        "accepted_at",
    ):

        changed = dict(context)
        del changed[field]

        denied(
            lambda: resume(ctx=changed),
            "Missing context field rejected: " + field,
        )

    check(
        no_enrollment(),
        "Invalid context creates no enrollment",
    )


    for permission in (
        "terminal_admin_access",
        "enroll",
        "replace",
        "revoke",
    ):

        permissions.remove(permission)

        denied(
            resume,
            "Permission rechecked: " + permission,
        )

        permissions.add(permission)

    active_users.remove(101)

    denied(
        resume,
        "Inactive original administrator rejected",
    )

    active_users.add(101)

    db.execute("""
        UPDATE wccr_terminal_employee_policy_v1
        SET replacement_allowed=0
        WHERE user_id=201
    """)

    denied(
        resume,
        "Changed employee policy rejected",
    )

    db.execute("""
        UPDATE wccr_terminal_employee_policy_v1
        SET replacement_allowed=1
        WHERE user_id=201
    """)

    check(
        no_enrollment(),
        "Rejected continuations create no enrollment",
    )

    db.rollback()

    db.execute("BEGIN")

    db.execute("""
        UPDATE wccr_terminal_fingerprint_v1
        SET state='active', revoked_at=NULL
        WHERE id=12
    """)

    denied(
        resume,
        "Completed approval without revoked binding rejected",
    )

    db.rollback()

    db.execute("BEGIN")

    db.execute("""
        INSERT INTO wccr_terminal_fingerprint_v1
        VALUES (13,2,201,2,33,'active','verified',NULL)
    """)

    denied(
        resume,
        "Conflicting fingerprint slot rejected",
    )

    db.rollback()

    db.execute("BEGIN")

    # Validate the actual reconciliation action
    # with the existing context validator.

    reconcile_context = dict(
        context,
        action="MAINTENANCE_RECONCILE",
    )

    db.execute(
        "SAVEPOINT test_reconcile_action"
    )

    reconciled = resume(ctx=reconcile_context)

    check(
        reconciled["state"] == "queued",
        "Actual reconciliation action accepted",
    )

    db.execute(
        "ROLLBACK TO test_reconcile_action"
    )

    db.execute(
        "RELEASE test_reconcile_action"
    )

    check(
        no_enrollment(),
        "Reconciliation test rollback verified",
    )

    result = resume()

    check(
        result["state"] == "queued",
        "Actual enrollment intent created",
    )

    enrollment_id = result["enrollment_intent_id"]

    row = db.execute(
        """
        SELECT actor_id,terminal_id,user_id,
               finger_slot,state
        FROM wccr_terminal_enrollment_intent_v1
        WHERE id=?
        """,
        (enrollment_id,),
    ).fetchone()

    check(
        row == (101,1,201,2,"queued"),
        "Original actor and exact replacement slot preserved",
    )

    check(
        count(module.TABLE) == 1,
        "Durable continuation record created",
    )

    again = resume()

    check(
        again["state"] == "already_continued"
        and again["enrollment_intent_id"] == enrollment_id,
        "Repeated confirmation returns original enrollment",
    )

    check(
        count(
            "wccr_terminal_enrollment_intent_v1"
        ) == 1,
        "Duplicate enrollment prevented",
    )

    db.rollback()

    check(
        no_enrollment(),
        "Outer rollback removes enrollment and continuation",
    )

    db.execute("BEGIN")

    real_service = module.EnrollmentIntentService

    class InvalidResultService:

        def __init__(self, connection, bridge):

            self.real = real_service(
                connection,
                bridge,
            )

        def create(self, *args):

            result = self.real.create(*args)
            result["finger_slot"] = 1

            return result

    with patch.object(
        module,
        "EnrollmentIntentService",
        InvalidResultService,
    ):

        denied(
            resume,
            "Unexpected enrollment slot rejected",
        )

    check(
        no_enrollment(),
        "Savepoint removes invalid enrollment writes",
    )

    db.rollback()

    db.execute("BEGIN")

    result = resume()

    db.commit()

    db.execute("BEGIN")

    check(
        resume()["state"] == "already_continued",
        "Idempotency persists after commit",
    )

    check(
        count(
            "wccr_terminal_enrollment_intent_v1"
        ) == 1,
        "Only one committed replacement enrollment",
    )

    check(
        db.execute("""
            SELECT state
            FROM wccr_terminal_fingerprint_v1
            WHERE id=11
        """).fetchone()[0] == "active",
        "Other registered fingerprint preserved",
    )

    check(
        db.execute("""
            SELECT state
            FROM wccr_terminal_fingerprint_v1
            WHERE id=12
        """).fetchone()[0] == "revoked",
        "Old binding remains revoked",
    )

    db.rollback()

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
print("ENROLLMENT INTENT SERVICE: ACTUAL")
print("REVOKED BINDING VALIDATION: ACTUAL")
print("SLOT PROJECTION: ACTUAL")
print("CONTINUATION PERSISTENCE: ACTUAL")
print("SQLITE COMMIT AND ROLLBACK: ACTUAL")
print("MAINTENANCE APPROVAL INPUT: FIXTURE")
print("MAINTENANCE CONTEXT VALIDATION: ACTUAL")
print("AUTHORIZATION: CONTROLLED FIXTURE")
print("PRODUCTION DATABASE: NOT OPENED")
print("CORE REPLACEMENT CONTINUATION TESTS: PASS")
print("=" * 76)