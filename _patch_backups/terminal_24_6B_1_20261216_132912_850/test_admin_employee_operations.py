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

ast.parse(
    candidate.read_text(encoding="utf-8-sig")
)

print("PASS: Candidate Python syntax")

spec = importlib.util.spec_from_file_location(
    "wccr_operations_candidate",
    candidate,
)

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

from services.terminal_enrollment_intent_v1 import (
    install_schema,
)


def check(condition, label):

    if not condition:
        raise AssertionError(label)

    print("PASS:", label, flush=True)


def denied(callback, label):

    try:
        callback()

    except (
        PermissionError,
        ValueError,
    ):

        print("PASS:", label)
        return

    raise AssertionError(label)


db = sqlite3.connect(":memory:")

db.execute("PRAGMA foreign_keys=ON")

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
""")

db.execute("BEGIN")

install_schema(db)

check(
    db.in_transaction,
    "Actual enrollment intent schema installed",
)

db.executemany(
    'INSERT INTO "user" VALUES (?,?,?,?)',
    [
        (101, "ADMIN", "admin", 1),
        (102, "DELEGATED", "user", 1),
        (201, "ALPHA", "user", 1),
        (202, "BETA", "user", 1),
        (203, "GAMMA", "user", 1),
        (204, "TECH", "technician", 1),
        (205, "DISABLED", "user", 0),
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
        (203, 1, 1, 1),
        (204, 1, 1, 1),
        (205, 1, 1, 1),
    ],
)

db.execute("""
    INSERT INTO wccr_terminal_fingerprint_v1
    VALUES (1,1,202,1,21,'active','verified')
""")

db.commit()

context = {
    "terminal_id": 1,
    "terminal_uid": "TEST-TERMINAL",
    "scanner_uid": "02:00:00:00:00:01",
    "key_id": str(uuid.uuid4()),
    "session_id": str(uuid.uuid4()),
}

actor = [101]

session_valid = [True]

permissions = {
    "terminal_admin_access",
    "enroll",
    "replace",
}

active_users = {
    101, 102, 201, 202, 203, 204, 205,
}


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
                "Session denied"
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
            and user_id in (201, 202, 203)
        )


def register(
    uid=201,
    slot=1,
    token="TEST-TOKEN",
):

    return module.register_fingerprint(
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


def count_intents():

    return db.execute(
        """
        SELECT COUNT(*)
        FROM wccr_terminal_enrollment_intent_v1
        """
    ).fetchone()[0]


with patch.object(
    module,
    "TerminalErpBridge",
    BridgeFixture,
):

    db.execute("BEGIN")

    denied(
        lambda: register(slot=2),
        "Second slot cannot precede first slot",
    )

    denied(
        lambda: register(slot=3),
        "Third fingerprint rejected",
    )

    denied(
        lambda: register(slot=True),
        "Boolean slot rejected",
    )

    denied(
        lambda: register(uid=True),
        "Boolean employee identity rejected",
    )

    denied(
        lambda: register(token="INVALID"),
        "Invalid admin token rejected",
    )

    session_valid[0] = False

    denied(
        register,
        "Expired admin session rejected",
    )

    session_valid[0] = True

    permissions.remove("terminal_admin_access")

    denied(
        register,
        "Admin permission required",
    )

    permissions.add("terminal_admin_access")

    permissions.remove("enroll")

    denied(
        register,
        "Enrollment permission required",
    )

    permissions.add("enroll")

    denied(
        lambda: register(uid=204),
        "Technician rejected",
    )

    denied(
        lambda: register(uid=205),
        "Disabled time tracking rejected",
    )

    active_users.remove(201)

    denied(
        register,
        "Inactive target account rejected",
    )

    active_users.add(201)

    check(
        count_intents() == 0,
        "Denied requests create no enrollment intent",
    )

    result = register()

    check(
        result["state"] == "queued",
        "Actual enrollment intent created",
    )

    row = db.execute(
        """
        SELECT actor_id,
               terminal_id,
               user_id,
               finger_slot,
               state
        FROM wccr_terminal_enrollment_intent_v1
        WHERE id=?
        """,
        (result["intent_id"],),
    ).fetchone()

    check(
        row == (101, 1, 201, 1, "queued"),
        "Actual persisted actor and target verified",
    )

    denied(
        register,
        "Duplicate queued registration rejected",
    )

    check(
        count_intents() == 1,
        "Duplicate request creates no extra intent",
    )

    check(
        db.in_transaction,
        "Outer transaction remains active",
    )

    db.rollback()

    check(
        count_intents() == 0,
        "Outer rollback removes actual queued intent",
    )

    db.execute("BEGIN")

    actor[0] = 102

    result = register(
        uid=202,
        slot=2,
    )

    row = db.execute(
        """
        SELECT actor_id,user_id,finger_slot
        FROM wccr_terminal_enrollment_intent_v1
        WHERE id=?
        """,
        (result["intent_id"],),
    ).fetchone()

    check(
        row == (102, 202, 2),
        "Delegated employee registers second fingerprint",
    )

    db.rollback()

    db.execute("BEGIN")

    db.execute("""
        INSERT INTO wccr_terminal_fingerprint_v1
        VALUES (2,2,201,1,99,'active','verified')
    """)

    denied(
        register,
        "Occupied slot on another terminal rejected",
    )

    db.rollback()

    db.execute("BEGIN")

    db.execute("""
        INSERT INTO wccr_terminal_fingerprint_v1
        VALUES (3,1,201,1,41,'revoked','verified')
    """)

    permissions.remove("replace")

    denied(
        register,
        "Previously registered slot requires replacement permission",
    )

    permissions.add("replace")

    db.execute("""
        UPDATE wccr_terminal_employee_policy_v1
        SET replacement_allowed=0
        WHERE user_id=201
    """)

    denied(
        register,
        "Replacement policy enforced for historical slot",
    )

    db.rollback()

    db.execute("BEGIN")

    db.execute("""
        INSERT INTO wccr_terminal_fingerprint_v1
        VALUES (4,1,203,1,51,'recovery_required',NULL)
    """)

    denied(
        register,
        "Unfinished terminal enrollment blocks registration",
    )

    check(
        count_intents() == 0,
        "Recovery block creates no intent",
    )

    db.rollback()

    db.execute("BEGIN")

    db.execute("""
        UPDATE wccr_terminals_v1
        SET enabled=0
        WHERE id=1
    """)

    denied(
        register,
        "Disabled terminal rejected",
    )

    db.rollback()

    db.execute("BEGIN")

    result = register()

    db.commit()

    check(
        count_intents() == 1,
        "Authorized registration persists after outer commit",
    )

    check(
        db.execute(
            """
            SELECT COUNT(*)
            FROM wccr_terminal_fingerprint_v1
            """
        ).fetchone()[0] == 1,
        "Existing fingerprints remain unchanged",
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
print("ENROLLMENT INTENT SERVICE: ACTUAL")
print("ENROLLMENT INTENT SCHEMA: ACTUAL")
print("SQLITE COMMIT AND ROLLBACK: ACTUAL")
print("FINGERPRINT SLOT PROJECTION: ACTUAL")
print("AUTHORIZATION BRIDGE: CONTROLLED FIXTURE")
print("ADMIN SESSION: CONTROLLED FIXTURE")
print("DATABASE: ISOLATED MEMORY ONLY")
print("CORE REGISTER OPERATION TESTS: PASS")
print("=" * 76)