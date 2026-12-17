import ast
import sys
import sqlite3
import importlib.util

from pathlib import Path

root = Path(sys.argv[1])
candidate = Path(sys.argv[2])

sys.path.insert(0, str(root))

ast.parse(candidate.read_text(encoding="utf-8-sig"))

spec = importlib.util.spec_from_file_location(
    "wccr_employee_maintenance_candidate",
    candidate,
)

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

from services.terminal_permission_registry_v1 import (
    required_permissions,
)

from services.terminal_maintenance_admin_v1 import (
    authorization as technical_authorization,
)

from services.terminal_erp_bridge_v1 import (
    TerminalErpBridge,
)


def check(condition, label):

    if not condition:
        raise AssertionError(label)

    print("PASS:", label, flush=True)


check(
    module.TerminalErpBridge is TerminalErpBridge,
    "Actual ERP permission bridge",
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
""")

db.execute("BEGIN")

db.executemany(
    'INSERT INTO "user" VALUES (?,?,?,?)',
    [
        (101,"DELEGATED","user",1),
        (102,"UNAUTHORIZED","user",1),
        (201,"EMPLOYEE","user",1),
        (202,"PROTECTED","superadmin",1),
        (203,"TECHNICIAN","technician",1),
        (204,"NO_TRACKING","user",0),
    ],
)

db.executemany(
    "INSERT INTO wccr_terminals_v1 VALUES (?,?)",
    [(1,1),(2,0)],
)

db.executemany(
    """
    INSERT INTO wccr_terminal_employee_policy_v1
    VALUES (?,1,1,1)
    """,
    [(201,), (202,), (203,), (204,)],
)

active_users = {101,102,201,202,203,204}


def account_active(uid):

    return uid in active_users


def grant(uid, action, effect="ALLOW"):

    rights = required_permissions(action)

    check(
        bool(rights),
        "Registered permission action: " + action,
    )

    for code in rights:

        db.execute(
            """
            INSERT OR REPLACE INTO erp_access_override
            VALUES (?,?,?)
            """,
            (uid,code,effect),
        )


def remove(uid, action):

    for code in required_permissions(action):

        db.execute(
            """
            DELETE FROM erp_access_override
            WHERE user_id=? AND permission_code=?
            """,
            (uid,code),
        )


def adapter(
    actor=101,
    terminal=1,
    employee=201,
    replacement=False,
):

    return module.authorization(
        db,
        authenticated_actor_id=actor,
        terminal_id=terminal,
        user_id=employee,
        account_active=account_active,
        replacement=replacement,
    )


def allowed(
    actor=101,
    terminal=1,
    employee=201,
    replacement=False,
):

    return adapter(
        actor,
        terminal,
        employee,
        replacement,
    )(actor,terminal,"delete_one")


check(
    not allowed(),
    "Employee without permissions denied",
)

grant(101,"terminal_admin_access")

check(
    not allowed(),
    "Administration permission alone insufficient",
)

grant(101,"revoke")

check(
    allowed(),
    "Delegated employee deletion authorized",
)

check(
    not allowed(actor=102),
    "Unprivileged employee denied",
)

check(
    not allowed(replacement=True),
    "Replacement without enroll and replace denied",
)

grant(101,"enroll")

check(
    not allowed(replacement=True),
    "Enrollment permission alone insufficient for replacement",
)

grant(101,"replace")

check(
    allowed(replacement=True),
    "Delegated employee replacement authorized",
)

bound = adapter()

check(
    not bound(102,1,"delete_one"),
    "Actor substitution rejected",
)

check(
    not bound(101,2,"delete_one"),
    "Terminal substitution rejected",
)

check(
    not bound(101,True,"delete_one"),
    "Boolean terminal identity rejected",
)

check(
    not bound(True,1,"delete_one"),
    "Boolean actor identity rejected",
)

for action in (
    "delete_all",
    "clear_all",
    "technical_delete",
    "maintenance_delete_one",
    "",
    None,
):

    check(
        not bound(101,1,action),
        "Unsupported action rejected: " + str(action),
    )

check(
    not allowed(terminal=2),
    "Disabled terminal rejected",
)

check(
    not allowed(employee=101),
    "Self-targeting denied",
)

check(
    not allowed(employee=202),
    "Protected Superadmin target denied",
)

check(
    not allowed(employee=203),
    "Ineligible technician target denied",
)

check(
    not allowed(employee=204),
    "Employee without time tracking denied",
)

check(
    not allowed(employee=203, replacement=True),
    "Technician replacement denied",
)

check(
    not allowed(employee=204, replacement=True),
    "Replacement without time tracking denied",
)

check(
    not allowed(employee=999),
    "Unknown employee denied",
)

# Account remains active in the test provider,
# but no longer exists in the actual user table.

active_users.add(999)

check(
    not allowed(employee=999),
    "Missing database employee rejected",
)

active_users.remove(999)

# Eligibility must be checked on every authorization,
# not only when the adapter is constructed.

existing_adapter = adapter()

db.execute(
    """
    UPDATE "user"
    SET employee_time_tracking_enabled=0
    WHERE id=201
    """
)

check(
    not existing_adapter(101,1,"delete_one"),
    "Disabled time tracking invalidates existing adapter",
)

db.execute(
    """
    UPDATE "user"
    SET employee_time_tracking_enabled=1
    WHERE id=201
    """
)

check(
    existing_adapter(101,1,"delete_one"),
    "Restored time tracking permits authorized deletion",
)

db.execute(
    """
    UPDATE "user"
    SET role='technician'
    WHERE id=201
    """
)

check(
    not existing_adapter(101,1,"delete_one"),
    "Role change invalidates existing adapter",
)

db.execute(
    """
    UPDATE "user"
    SET role='user'
    WHERE id=201
    """
)

check(
    existing_adapter(101,1,"delete_one"),
    "Eligible employee scope restored",
)


active_users.remove(101)

check(
    not bound(101,1,"delete_one"),
    "Inactive actor rejected on existing adapter",
)

active_users.add(101)

active_users.remove(201)

check(
    not bound(101,1,"delete_one"),
    "Inactive target rejected on existing adapter",
)

active_users.add(201)

grant(101,"revoke","DENY")

check(
    not bound(101,1,"delete_one"),
    "Explicit revoke DENY enforced",
)

grant(101,"revoke")

grant(101,"terminal_admin_access","DENY")

check(
    not bound(101,1,"delete_one"),
    "Explicit administration DENY enforced",
)

grant(101,"terminal_admin_access")

remove(101,"replace")

check(
    not allowed(replacement=True),
    "Removed replacement permission enforced",
)

check(
    allowed(),
    "Ordinary deletion remains authorized",
)

grant(101,"replace")

db.execute("""
    UPDATE wccr_terminal_employee_policy_v1
    SET replacement_allowed=0
    WHERE user_id=201
""")

check(
    not allowed(replacement=True),
    "Employee replacement policy enforced",
)

db.execute("""
    UPDATE wccr_terminal_employee_policy_v1
    SET replacement_allowed=1
    WHERE user_id=201
""")

check(
    allowed(replacement=True),
    "Valid replacement policy restored",
)

# Verify that the original technical authorization
# has not been broadened.

grant(101,"maintenance_delete_one")
grant(101,"maintenance_delete_all")

technical = technical_authorization(db,101)

check(
    not technical(101,1,"delete_one"),
    "Delegated actor cannot perform technical deletion",
)

check(
    not technical(101,1,"delete_all"),
    "Delegated actor cannot clear scanner",
)

check(
    not adapter()(101,1,"delete_all"),
    "Employee adapter cannot clear scanner",
)

before = db.total_changes

for _ in range(5):

    check(
        allowed(replacement=True),
        "Repeated authorization remains valid",
    )

check(
    db.total_changes == before,
    "Authorization performs no database writes",
)

check(
    db.in_transaction,
    "Caller transaction preserved",
)

db.rollback()

check(
    not db.in_transaction,
    "Caller rollback completed",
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
print("ERP PERMISSION BRIDGE: ACTUAL")
print("PERMISSION REGISTRY: ACTUAL")
print("TECHNICAL AUTHORIZATION: ACTUAL")
print("ACCOUNT ACTIVITY PROVIDER: CONTROLLED FIXTURE")
print("DATABASE: ISOLATED MEMORY ONLY")
print("EMPLOYEE MAINTENANCE AUTHORIZATION CORE TESTS: PASS")
print("=" * 76)