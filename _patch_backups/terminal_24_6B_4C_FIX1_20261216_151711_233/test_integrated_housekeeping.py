import ast
import hashlib
import importlib.util
import sqlite3
import sys
import time
from pathlib import Path
from unittest.mock import patch

root = Path(sys.argv[1])
previous = Path(sys.argv[2])

sys.path.insert(0, str(root))

services = root / "services"
candidate = previous / "candidate"

def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print("PASS:", message, flush=True)

def digest(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()

names = (
    "terminal_admin_scanner_safety_v1",
    "terminal_admin_employee_operations_v1",
    "terminal_admin_employee_catalog_v1",
)

protected = {
    names[1] + ".py":
        "61699C098C68274DA530A9F5743C2B06E9A2B56987231FDE9B1738AD1D1BFB3B",
    names[2] + ".py":
        "8D2BF54404864DB7E7955C8E783B780ACE3551D57BA43A30842EAC43D625382D",
    "terminal_employee_delete_intent_v1.py":
        "A187563895EB0859AD16315F38B062D485136C0D0F5173B6C0CAA2BCD4420887",
    "terminal_employee_delete_router_v1.py":
        "C8C2E548185D9D1FD82A590543DCACB36E8486EE6A3A26EFCCA2C170E315BEB8",
    "terminal_admin_replacement_continuation_v1.py":
        "F2594B48DF69BD88CCF4F64048E0EF776285DD07391EF1FBEBB1D0D4CEB465F7",
    "terminal_admin_http_v1.py":
        "EE2D3D1120CADA2D84DA12C826FA754F245F42E59D11D36ACC9930E7C3F7158E",
}

for name, expected in protected.items():
    check(
        digest(services / name) == expected,
        "Production checkpoint: " + name,
    )

check(
    digest(candidate / (names[0] + ".py"))
    == "67120096AFEFA5647E51B993D7C1F89418F1D6AC14EAA1C23BCD5A5834885F70",
    "Safety candidate checkpoint",
)

check(
    digest(candidate / (names[1] + ".py"))
    == "76CE7689BB67B756B0E85473F8BC5C08212554D8D69A92BF34FDC47F07C52C1A",
    "Operations candidate checkpoint",
)

for name in names[1:]:
    check(
        digest(previous / "original" / (name + ".py"))
        == protected[name + ".py"],
        "Original backup checkpoint: " + name,
    )

def load_candidate(name):
    qualified = "services." + name
    path = candidate / (name + ".py")

    spec = importlib.util.spec_from_file_location(
        qualified, path
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[qualified] = module
    spec.loader.exec_module(module)

    check(
        Path(module.__file__).resolve()
        == path.resolve(),
        "Actual candidate loaded: " + name,
    )

    return module

safety = load_candidate(names[0])
operations = load_candidate(names[1])
catalog = load_candidate(names[2])

from services import terminal_employee_delete_intent_v1 as deletion
from services.terminal_admin_identity_v1 import AdminIdentityRejected

# ============================================================
# ISOLATED DATABASE
# ============================================================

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

CREATE TABLE wccr_terminal_enrollment_intent_v1 (
    id INTEGER PRIMARY KEY,
    terminal_id INTEGER NOT NULL,
    state TEXT NOT NULL
);

CREATE TABLE wccr_terminal_maintenance_approval_v1 (
    id INTEGER PRIMARY KEY,
    terminal_id INTEGER NOT NULL,
    state TEXT NOT NULL,
    expires_at INTEGER
);

CREATE TABLE wccr_terminal_employee_delete_intent_v1 (
    id INTEGER PRIMARY KEY,
    terminal_id INTEGER NOT NULL,
    state TEXT NOT NULL,
    expires_at INTEGER,
    finished_at INTEGER,
    error_code TEXT
);

INSERT INTO "user" VALUES
    (101, 'ADMIN_EMPLOYEE', 'user', 1),
    (201, 'TEST_EMPLOYEE', 'user', 1);

INSERT INTO wccr_terminals_v1 VALUES
    (1, 1), (2, 1);

INSERT INTO wccr_terminal_employee_policy_v1
VALUES (201, 1, 1, 1);

INSERT INTO wccr_terminal_fingerprint_v1
VALUES (
    301, 1, 201, 1, 10,
    'active', '2026-12-16T12:00:00', NULL
);
""")

db.commit()
db.execute("BEGIN")

check(
    db.execute("PRAGMA database_list").fetchone()[2] == "",
    "SQLite memory only",
)

context = {"terminal_id": 1}
token = "isolated-test-session"

allowed = {
    "terminal_admin_access",
    "terminal_employee_view",
    "enroll",
    "replace",
    "revoke",
}

active_users = {101, 201}

def account_active(user_id):
    return user_id in active_users

class TestSessions:
    def authorize(
        self, connection, *,
        context, session_token,
        account_active, activity=False
    ):
        check(
            connection is db,
            "Session uses isolated connection",
        )

        if (
            context["terminal_id"] != 1
            or session_token != token
            or not account_active(101)
        ):
            raise AdminIdentityRejected(
                "Test session rejected"
            )

        return {
            "user_id": 101,
            "terminal_id": 1,
        }

sessions = TestSessions()

class TestBridge:
    def __init__(self, connection, **kwargs):
        if connection is not db:
            raise AssertionError("Unexpected database")

    def __call__(
        self, actor_id, action,
        terminal_id, user_id
    ):
        return (
            actor_id == 101
            and action in allowed
            and (
                user_id is None
                or user_id == 201
            )
        )

def test_authorization(
    connection, *,
    authenticated_actor_id,
    terminal_id,
    user_id,
    account_active,
    replacement=False
):
    def authorize(actor, terminal, action):
        required = {
            "terminal_admin_access",
            "revoke",
        }

        if replacement:
            required.update(("enroll", "replace"))

        return (
            connection is db
            and authenticated_actor_id == actor == 101
            and terminal_id == terminal == 1
            and user_id == 201
            and action == "delete_one"
            and account_active(actor)
            and account_active(user_id)
            and required <= allowed
        )

    return authorize

calls = []

class StopBeforeMutation(Exception):
    pass

class EnrollmentBoundary:
    def __init__(self, connection, bridge):
        check(
            connection is db,
            "Enrollment boundary connection",
        )

    def create(self, *args, **kwargs):
        calls.append(("register", args))
        raise StopBeforeMutation()

def delete_boundary(connection, **kwargs):
    check(
        connection is db,
        "Delete boundary connection",
    )

    calls.append((
        kwargs["operation"],
        kwargs,
    ))

    raise StopBeforeMutation()

def get_catalog():
    result = catalog.employee_catalog(
        db,
        context=context,
        session_token=token,
        account_active=account_active,
        sessions=sessions,
    )

    employee = next(
        item for item in result["employees"]
        if item["user_id"] == 201
    )

    return result, employee["slots"]

def invoke(operation, slot):
    return operation(
        db,
        context=context,
        session_token=token,
        user_id=201,
        finger_slot=slot,
        account_active=account_active,
        sessions=sessions,
    )

def denied(operation, slot):
    before = len(calls)

    try:
        invoke(operation, slot)
    except PermissionError:
        pass
    else:
        raise AssertionError(
            "Operation was not rejected"
        )

    check(
        len(calls) == before,
        "Denied operation cannot reach mutation",
    )

def reaches_boundary(operation, slot, expected):
    before = len(calls)

    try:
        invoke(operation, slot)
    except StopBeforeMutation:
        pass
    else:
        raise AssertionError(
            "Expected mutation boundary"
        )

    check(
        len(calls) == before + 1
        and calls[-1][0] == expected,
        "Actual operation reaches boundary: " + expected,
    )

def all_buttons_disabled(slots):
    return all(
        not slot[key]
        for slot in slots
        for key in (
            "can_register",
            "can_delete",
            "can_reregister",
        )
    )

with (
    patch.object(
        operations,
        "TerminalErpBridge",
        TestBridge,
    ),
    patch.object(
        catalog,
        "TerminalErpBridge",
        TestBridge,
    ),
    patch.object(
        operations,
        "native_employee_authorization",
        test_authorization,
    ),
    patch.object(
        catalog,
        "native_employee_authorization",
        test_authorization,
    ),
    patch.object(
        operations,
        "EnrollmentIntentService",
        EnrollmentBoundary,
    ),
    patch.object(
        operations,
        "queue_native_delete",
        delete_boundary,
    ),
):

    print("CORE 1: AVAILABLE TERMINAL")

    result, slots = get_catalog()

    check(
        result["terminal_busy"] is False,
        "Catalog reports available terminal",
    )

    check(
        slots[0]["can_delete"]
        and slots[0]["can_reregister"]
        and slots[1]["can_register"],
        "Correct available operation buttons",
    )

    reaches_boundary(
        operations.register_fingerprint,
        2, "register",
    )

    reaches_boundary(
        operations.delete_fingerprint,
        1, "delete",
    )

    reaches_boundary(
        operations.reregister_fingerprint,
        1, "reregister",
    )

    print("CORE 2: EVERY BUSY STATE")

    for table, states in safety.BUSY_RULES:

        for state in states:

            db.execute("SAVEPOINT busy_case")

            if table == "wccr_terminal_fingerprint_v1":
                db.execute(
                    """
                    INSERT INTO
                    wccr_terminal_fingerprint_v1
                    VALUES (999,1,201,2,99,?,NULL,NULL)
                    """,
                    (state,),
                )
            else:
                db.execute(
                    "INSERT INTO " + table
                    + "(terminal_id,state) VALUES (?,?)",
                    (1, state),
                )

            result, slots = get_catalog()

            check(
                result["terminal_busy"] is True,
                "Catalog busy: " + table + "/" + state,
            )

            check(
                all_buttons_disabled(slots),
                "All catalog mutation buttons disabled",
            )

            denied(
                operations.register_fingerprint, 2
            )

            denied(
                operations.delete_fingerprint, 1
            )

            denied(
                operations.reregister_fingerprint, 1
            )

            db.execute("ROLLBACK TO busy_case")
            db.execute("RELEASE busy_case")

            result, slots = get_catalog()

            check(
                result["terminal_busy"] is False,
                "Catalog recovers after busy state clears",
            )

    print("CORE 3: PERMISSION CHANGES")

    allowed.remove("revoke")

    result, slots = get_catalog()

    check(
        not slots[0]["can_delete"]
        and not slots[0]["can_reregister"]
        and slots[1]["can_register"],
        "Revoked permission reflected in catalog",
    )

    denied(operations.delete_fingerprint, 1)
    denied(operations.reregister_fingerprint, 1)

    allowed.add("revoke")
    allowed.remove("enroll")

    result, slots = get_catalog()

    check(
        not slots[1]["can_register"]
        and not slots[0]["can_reregister"]
        and slots[0]["can_delete"],
        "Enroll permission independently enforced",
    )

    denied(operations.register_fingerprint, 2)
    denied(operations.reregister_fingerprint, 1)

    allowed.add("enroll")

    print("CORE 4: FOREIGN SLOT")

    db.execute("SAVEPOINT foreign_slot")

    db.execute("""
        INSERT INTO wccr_terminal_fingerprint_v1
        VALUES (
            302,2,201,2,20,
            'active','verified',NULL
        )
    """)

    result, slots = get_catalog()

    check(
        not slots[1]["can_register"],
        "Foreign occupied slot not offered",
    )

    denied(operations.register_fingerprint, 2)

    db.execute("ROLLBACK TO foreign_slot")
    db.execute("RELEASE foreign_slot")

    print("CORE 5: VERIFIED HISTORY")

    db.execute("SAVEPOINT history_case")

    db.execute("""
        INSERT INTO wccr_terminal_fingerprint_v1
        VALUES (
            303,2,201,2,21,
            'revoked','verified','revoked'
        )
    """)

    allowed.remove("replace")

    result, slots = get_catalog()

    check(
        not slots[1]["can_register"],
        "Historical slot requires replacement permission",
    )

    denied(operations.register_fingerprint, 2)

    allowed.add("replace")

    result, slots = get_catalog()

    check(
        slots[1]["can_register"],
        "Historical slot available with replacement rights",
    )

    reaches_boundary(
        operations.register_fingerprint,
        2, "register",
    )

    db.execute("ROLLBACK TO history_case")
    db.execute("RELEASE history_case")

    print("CORE 6: EXPIRATION CONTRACT")

    for table, state in (
        (
            "wccr_terminal_employee_delete_intent_v1",
            "waiting_inventory",
        ),
        (
            "wccr_terminal_maintenance_approval_v1",
            "approved",
        ),
    ):

        db.execute("SAVEPOINT expiration_case")

        db.execute(
            "INSERT INTO " + table
            + "(terminal_id,state,expires_at)"
            + " VALUES (?,?,?)",
            (1, state, int(time.time()) - 60),
        )

        result, slots = get_catalog()

        print(
            "EXPIRED STATE:",
            table,
            state,
            "BUSY:",
            result["terminal_busy"],
        )

        # Do not bypass unresolved maintenance merely
        # because its wall-clock TTL has elapsed.

        check(
            result["terminal_busy"] is False,
            "Expired undispatched operation released",
        )

        db.execute("ROLLBACK TO expiration_case")
        db.execute("RELEASE expiration_case")

    print("CORE 7: TRANSACTION AND INTEGRITY")

    check(
        db.in_transaction,
        "Outer transaction preserved",
    )

    check(
        db.execute(
            "SELECT COUNT(*) "
            "FROM wccr_terminal_fingerprint_v1"
        ).fetchone()[0] == 1,
        "Original fingerprint fixture unchanged",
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

db.rollback()
db.close()

for name, expected in protected.items():
    check(
        digest(services / name) == expected,
        "Production unchanged: " + name,
    )

print("=" * 76)
print("CATALOG / OPERATIONS INTEGRATION: PASS")
print("MUTATION BOUNDARY TESTS: PASS")
print("EXPIRATION HOUSEKEEPING: PENDING")
print("PRODUCTION INSTALLATION: PENDING")
print("RESULT: B4A INTEGRATED CORE PASS")