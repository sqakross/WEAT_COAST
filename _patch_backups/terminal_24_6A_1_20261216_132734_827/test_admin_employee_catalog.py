import ast
import sys
import uuid
import sqlite3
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
    "wccr_catalog_candidate",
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

    except module.AdminIdentityRejected:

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
    terminal_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    finger_slot INTEGER NOT NULL,
    fingerprint_id INTEGER NOT NULL,
    state TEXT NOT NULL,
    verified_at TEXT
);

CREATE TABLE wccr_terminal_enrollment_intent_v1 (
    terminal_id INTEGER NOT NULL,
    state TEXT NOT NULL
);
""")

db.executemany(
    'INSERT INTO "user" VALUES (?,?,?,?)',
    [
        (101, "ADMIN", "admin", 1),
        (201, "ALPHA", "user", 1),
        (202, "BETA", "user", 1),
        (203, "GAMMA", "user", 1),
        (204, "TECH", "technician", 1),
        (205, "DISABLED", "user", 0),
        (206, "INACTIVE", "user", 1),
        (207, "OUTSIDE SCOPE", "user", 1),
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
        (206, 1, 1, 1),
        (207, 1, 1, 1),
    ],
)

db.executemany(
    """
    INSERT INTO wccr_terminal_fingerprint_v1
    VALUES (?,?,?,?,?,?)
    """,
    [
        (1, 202, 1, 21, "active", "verified"),
        (1, 203, 1, 31, "active", "verified"),
        (1, 203, 2, 32, "active", "verified"),
        (2, 201, 1, 99, "active", "verified"),
    ],
)

db.commit()
db.execute("BEGIN")

context = {
    "terminal_id": 1,
    "terminal_uid": "TEST-TERMINAL",
    "scanner_uid": "02:00:00:00:00:01",
    "key_id": str(uuid.uuid4()),
    "session_id": str(uuid.uuid4()),
}

permissions = {
    "terminal_admin_access",
    "terminal_employee_view",
    "enroll",
    "replace",
    "revoke",
}

allowed_users = {201, 202, 203}

session_valid = [True]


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
            or session_token != "TEST-ADMIN-TOKEN"
        ):

            raise module.AdminIdentityRejected(
                "Session denied"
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
        assert runtime_enabled is True

    def __call__(
        self,
        actor_id,
        action,
        terminal_id,
        user_id,
    ):

        assert actor_id == 101

        if action not in permissions:
            return False

        if action == "terminal_admin_access":
            return True

        if user_id not in allowed_users:
            return False

        if action in ("enroll", "replace", "revoke"):
            return terminal_id == 1

        return True


def active(uid):

    return uid != 206


def catalog(token="TEST-ADMIN-TOKEN"):

    return module.employee_catalog(
        db,
        context=context,
        session_token=token,
        account_active=active,
        sessions=SessionFixture(),
    )


def by_id(result):

    return {
        item["user_id"]: item
        for item in result["employees"]
    }


def no_operations(result):

    return all(
        not slot["can_register"]
        and not slot["can_reregister"]
        and not slot["can_delete"]
        for item in result["employees"]
        for slot in item["slots"]
    )


with patch.object(
    module,
    "TerminalErpBridge",
    BridgeFixture,
):

    before = tuple(db.iterdump())

    result = catalog()
    employees = by_id(result)

    check(
        set(employees) == {201, 202, 203},
        "Employee scope enforced",
    )

    check(
        employees[201]["employee_name"] == "ALPHA",
        "Employee display name",
    )

    check(
        employees[201]["registered_count"] == 0,
        "Foreign terminal fingerprint excluded",
    )

    check(
        employees[202]["registered_count"] == 1,
        "One registered fingerprint",
    )

    check(
        employees[203]["registered_count"] == 2,
        "Two registered fingerprints",
    )

    check(
        all(
            [slot["slot"] for slot in item["slots"]]
            == [1, 2]
            for item in employees.values()
        ),
        "Exactly two slots per employee",
    )

    check(
        employees[201]["slots"][0]["can_register"]
        and not employees[201]["slots"][1]["can_register"],
        "First available slot selected",
    )

    check(
        employees[202]["slots"][1]["can_register"],
        "Second fingerprint registration available",
    )

    check(
        employees[202]["slots"][0]["can_reregister"],
        "Replacement available for active slot",
    )

    check(
        employees[202]["slots"][0]["can_delete"],
        "Deletion available for active slot",
    )

    check(
        not employees[203]["slots"][0]["can_register"]
        and not employees[203]["slots"][1]["can_register"],
        "Third fingerprint prohibited",
    )

    check(
        all(
            "fingerprint_id" not in slot
            for item in employees.values()
            for slot in item["slots"]
        ),
        "Internal fingerprint identifiers not exposed",
    )

    check(
        tuple(db.iterdump()) == before,
        "Catalog performs no database writes",
    )

    denied(
        lambda: catalog("INVALID"),
        "Invalid administration token rejected",
    )

    session_valid[0] = False

    denied(
        catalog,
        "Expired administration session rejected",
    )

    session_valid[0] = True

    permissions.remove("terminal_admin_access")

    denied(
        catalog,
        "Administration permission required",
    )

    permissions.add("terminal_admin_access")

    permissions.remove("replace")

    check(
        not by_id(catalog())[202]["slots"][0]["can_reregister"],
        "Replacement permission enforced",
    )

    permissions.add("replace")

    permissions.remove("revoke")

    check(
        not by_id(catalog())[202]["slots"][0]["can_delete"],
        "Revocation permission enforced",
    )

    permissions.add("revoke")

    permissions.remove("enroll")

    check(
        not by_id(catalog())[201]["slots"][0]["can_register"],
        "Enrollment permission enforced",
    )

    permissions.add("enroll")

    db.execute("""
        UPDATE wccr_terminal_employee_policy_v1
        SET replacement_allowed=0
        WHERE user_id=202
    """)

    check(
        not by_id(catalog())[202]["slots"][0]["can_reregister"],
        "Employee replacement policy enforced",
    )

    db.execute("""
        UPDATE wccr_terminal_employee_policy_v1
        SET replacement_allowed=1,
            enrollment_allowed=0
        WHERE user_id=202
    """)

    item = by_id(catalog())[202]

    check(
        not item["slots"][1]["can_register"]
        and not item["slots"][0]["can_reregister"],
        "Employee enrollment policy enforced",
    )

    db.execute("""
        UPDATE wccr_terminal_employee_policy_v1
        SET enrollment_allowed=1
        WHERE user_id=202
    """)

    db.execute("""
        INSERT INTO wccr_terminal_enrollment_intent_v1
        VALUES (1, 'reserved')
    """)

    result = catalog()

    check(
        result["terminal_busy"]
        and no_operations(result),
        "Busy terminal blocks operations",
    )

    db.execute("""
        DELETE FROM wccr_terminal_enrollment_intent_v1
    """)

    db.execute("""
        UPDATE wccr_terminal_fingerprint_v1
        SET state='recovery_required'
        WHERE terminal_id=1
          AND user_id=202
          AND finger_slot=1
    """)

    item = by_id(catalog())[202]

    check(
        item["slots"][0]["state"] == "recovery_required",
        "Recovery state preserved",
    )

    check(
        all(
            not slot["can_register"]
            and not slot["can_reregister"]
            and not slot["can_delete"]
            for slot in item["slots"]
        ),
        "Recovery state blocks unsafe operations",
    )

    db.execute("""
        UPDATE wccr_terminal_fingerprint_v1
        SET state='active',
            verified_at=NULL
        WHERE terminal_id=1
          AND user_id=202
          AND finger_slot=1
    """)

    item = by_id(catalog())[202]

    check(
        item["slots"][0]["state"] == "unverified",
        "Unverified fingerprint preserved",
    )

    check(
        not item["slots"][0]["can_reregister"]
        and not item["slots"][1]["can_register"],
        "Unverified state blocks enrollment operations",
    )

    db.execute("""
        UPDATE wccr_terminals_v1
        SET enabled=0
        WHERE id=1
    """)

    denied(
        catalog,
        "Disabled terminal rejected",
    )

db.rollback()

check(
    db.execute("PRAGMA integrity_check").fetchone()[0]
    == "ok",
    "SQLite integrity",
)

db.close()

print("=" * 76)
print("FINGERPRINT SLOT PROJECTION: ACTUAL")
print("EMPLOYEE CATALOG: ACTUAL")
print("AUTHORIZATION BRIDGE: CONTROLLED FIXTURE")
print("ADMIN SESSION: CONTROLLED FIXTURE")
print("DATABASE: ISOLATED MEMORY ONLY")
print("CORE EMPLOYEE CATALOG TESTS: PASS")
print("=" * 76)