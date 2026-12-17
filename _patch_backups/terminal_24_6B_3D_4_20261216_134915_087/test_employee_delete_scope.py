import ast
import sys
import time
import uuid
import sqlite3
import importlib.util

from pathlib import Path

root = Path(sys.argv[1])
candidate = Path(sys.argv[2])

sys.path.insert(0, str(root))

ast.parse(candidate.read_text(encoding="utf-8-sig"))

spec = importlib.util.spec_from_file_location(
    "wccr_delete_scope_candidate",
    candidate,
)

scope = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scope)

from services import terminal_employee_delete_intent_v1 as deletion

from services.terminal_permission_registry_v1 import (
    required_permissions,
)

from services.terminal_employee_maintenance_authorization_v1 import (
    authorization,
)


def check(condition, label):

    if not condition:
        raise AssertionError(label)

    print("PASS:", label, flush=True)


def rejected(operation, label):

    try:

        operation()

    except (PermissionError, ValueError, sqlite3.IntegrityError):

        check(True, label)
        return

    raise AssertionError(label)


check(
    scope.authorization is authorization,
    "Actual employee authorization adapter",
)

check(
    scope.get_intent is deletion.get_intent,
    "Actual delete intent reader",
)

check(
    scope.active_binding is deletion.active_binding,
    "Actual verified binding validator",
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

CREATE TABLE erp_access_override (
    user_id INTEGER NOT NULL,
    permission_code TEXT NOT NULL,
    effect TEXT NOT NULL,
    PRIMARY KEY(user_id,permission_code)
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

CREATE TABLE wccr_terminal_inventory_request_v1 (
    request_id TEXT PRIMARY KEY
);
""")

db.execute("BEGIN")

deletion.install_schema(db)
scope.install_schema(db)

check(
    db.in_transaction,
    "Actual schemas preserve caller transaction",
)

db.executemany(
    'INSERT INTO "user" VALUES (?,?,?,?)',
    [
        (101,"DELEGATED","user",1),
        (102,"UNAUTHORIZED","user",1),
        (201,"EMPLOYEE","user",1),
        (202,"OTHER","user",1),
    ],
)

db.execute(
    "INSERT INTO wccr_terminals_v1 VALUES (1,1)"
)

db.executemany(
    """
    INSERT INTO wccr_terminal_employee_policy_v1
    VALUES (?,1,1,1)
    """,
    [(201,), (202,)],
)

db.executemany(
    """
    INSERT INTO wccr_terminal_fingerprint_v1
    VALUES (?,?,?,?,?,'active',?)
    """,
    [
        (301,1,201,1,10,"2026-12-16T12:00:00"),
        (302,1,201,2,11,"2026-12-16T12:00:00"),
        (303,1,202,1,12,"2026-12-16T12:00:00"),
    ],
)

active_users = {101,102,201,202}


def account_active(uid):

    return uid in active_users


def grant(action, effect="ALLOW"):

    rights = required_permissions(action)

    check(
        bool(rights),
        "Registered action: " + action,
    )

    for code in rights:

        db.execute(
            """
            INSERT OR REPLACE INTO erp_access_override
            VALUES (101,?,?)
            """,
            (code,effect),
        )


grant("terminal_admin_access")
grant("revoke")

now = int(time.time())


def create_intent(
    actor=101,
    employee=201,
    slot=1,
    binding=301,
    target=10,
    reason="Native employee deletion",
):

    intent_id = str(uuid.uuid4())
    request_id = str(uuid.uuid4())

    db.execute(
        """
        INSERT INTO wccr_terminal_inventory_request_v1
        VALUES (?)
        """,
        (request_id,),
    )

    db.execute(
        f"""
        INSERT INTO {deletion.TABLE} (
            intent_id,
            terminal_id,
            actor_id,
            user_id,
            binding_id,
            binding_verified_at,
            finger_slot,
            target_id,
            inventory_request_id,
            reason,
            created_at,
            expires_at,
            state
        )
        VALUES (
            ?,1,?,?,?,
            '2026-12-16T12:00:00',
            ?,?,?,?,?,?,
            'waiting_inventory'
        )
        """,
        (
            intent_id,
            actor,
            employee,
            binding,
            slot,
            target,
            request_id,
            reason,
            now,
            now+120,
        ),
    )

    return intent_id


def bind(intent_id, **changes):

    args = {
        "intent_id": intent_id,
        "authenticated_actor_id": 101,
        "terminal_id": 1,
        "user_id": 201,
        "finger_slot": 1,
        "binding_id": 301,
        "target_id": 10,
        "operation": "delete",
        "account_active": account_active,
    }

    args.update(changes)

    return scope.bind_intent(db, **args)


def expire(intent_id):

    db.execute(
        f"""
        UPDATE {deletion.TABLE}
        SET state='expired',
            finished_at=?,
            error_code='TEST_EXPIRED'
        WHERE intent_id=?
        """,
        (now,intent_id),
    )


intent_id = create_intent()

rejected(
    lambda: scope.authorize_intent(
        db,
        intent_id=intent_id,
        account_active=account_active,
    ),
    "Unbound intent cannot obtain native authorization",
)

for field, value in (
    ("authenticated_actor_id",102),
    ("terminal_id",2),
    ("user_id",202),
    ("finger_slot",2),
    ("binding_id",302),
    ("target_id",11),
    ("operation","clear_all"),
    ("finger_slot",True),
):

    rejected(
        lambda f=field,v=value: bind(
            intent_id,
            **{f:v},
        ),
        "Substituted identity rejected: " + field,
    )

check(
    scope.load_scope(db,intent_id) is None,
    "Rejected requests created no scope",
)

rejected(
    lambda: bind(
        intent_id,
        operation="reregister",
    ),
    "Replacement requires additional permissions",
)

saved = bind(intent_id)

check(
    saved["operation"] == "delete"
    and saved["user_id"] == 201
    and saved["binding_id"] == 301
    and saved["target_id"] == 10,
    "Exact employee fingerprint scope persisted",
)

rejected(
    lambda: bind(intent_id),
    "Duplicate scope rejected",
)

authorize = scope.authorize_intent(
    db,
    intent_id=intent_id,
    account_active=account_active,
)

check(
    authorize(101,1,"delete_one"),
    "Delegated deletion authorized by persisted scope",
)

check(
    not authorize(102,1,"delete_one"),
    "Actor substitution denied",
)

check(
    not authorize(101,2,"delete_one"),
    "Terminal substitution denied",
)

check(
    not authorize(101,1,"delete_all"),
    "Clear all denied",
)

rejected(
    lambda: db.execute(
        f"""
        UPDATE {scope.TABLE}
        SET user_id=202
        WHERE intent_id=?
        """,
        (intent_id,),
    ),
    "Immutable scope rejects update",
)

rejected(
    lambda: db.execute(
        f"DELETE FROM {scope.TABLE} WHERE intent_id=?",
        (intent_id,),
    ),
    "Immutable scope rejects deletion",
)

grant("revoke","DENY")

check(
    not authorize(101,1,"delete_one"),
    "Permission revocation invalidates existing authorization",
)

grant("revoke")

active_users.remove(101)

check(
    not authorize(101,1,"delete_one"),
    "Inactive actor invalidates authorization",
)

active_users.add(101)

db.execute(
    f"""
    UPDATE {deletion.TABLE}
    SET target_id=11
    WHERE intent_id=?
    """,
    (intent_id,),
)

check(
    not authorize(101,1,"delete_one"),
    "Changed intent target invalidates authorization",
)

db.execute(
    f"""
    UPDATE {deletion.TABLE}
    SET target_id=10
    WHERE intent_id=?
    """,
    (intent_id,),
)

check(
    authorize(101,1,"delete_one"),
    "Original intent identity restored",
)

expire(intent_id)

check(
    not authorize(101,1,"delete_one"),
    "Expired intent cannot authorize dispatch",
)

# A reason string alone never creates replacement scope.

reason_only = create_intent(
    reason="Fingerprint replacement requested from terminal administration",
)

check(
    scope.load_scope(db,reason_only) is None,
    "Replacement reason alone has no authority",
)

expire(reason_only)

grant("enroll")
grant("replace")

replacement_id = create_intent()

replacement = bind(
    replacement_id,
    operation="reregister",
)

check(
    replacement["operation"] == "reregister",
    "Explicit replacement operation persisted",
)

replacement_authorize = scope.authorize_intent(
    db,
    intent_id=replacement_id,
    account_active=account_active,
)

check(
    replacement_authorize(101,1,"delete_one"),
    "Authorized replacement scope accepted",
)

grant("replace","DENY")

check(
    not replacement_authorize(101,1,"delete_one"),
    "Replacement permission rechecked",
)

grant("replace")

expire(replacement_id)

# Verify persistence across commit and transaction rollback.

db.commit()

db.execute("BEGIN")

check(
    scope.load_scope(db,replacement_id) == replacement,
    "Committed replacement scope remains durable",
)

rollback_id = create_intent()

bind(rollback_id)

check(
    scope.load_scope(db,rollback_id) is not None,
    "Scope visible inside transaction",
)

db.rollback()

db.execute("BEGIN")

check(
    scope.load_scope(db,rollback_id) is None,
    "Caller rollback removes uncommitted scope",
)

check(
    deletion.get_intent(db,rollback_id) is None,
    "Caller rollback removes associated intent",
)

check(
    scope.load_scope(db,replacement_id) == replacement,
    "Rollback preserves earlier committed scope",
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

db.rollback()
db.close()

print("=" * 76)
print("ACTUAL DELETE INTENT SCHEMA: VERIFIED")
print("ACTUAL DELETE INTENT READER: VERIFIED")
print("ACTUAL BINDING VALIDATOR: VERIFIED")
print("ACTUAL EMPLOYEE AUTHORIZATION: VERIFIED")
print("DELETE INTENT CREATION: CONTROLLED FIXTURE")
print("ACCOUNT ACTIVITY: CONTROLLED FIXTURE")
print("DATABASE: ISOLATED MEMORY ONLY")
print("EMPLOYEE DELETE SCOPE CORE TESTS: PASS")
print("=" * 76)