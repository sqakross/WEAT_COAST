import ast
import sys
import sqlite3
import importlib.util
from pathlib import Path
from unittest.mock import patch

root = Path(sys.argv[1])
candidate = Path(sys.argv[2])

sys.path.insert(0, str(root))

source = candidate.read_text(encoding="utf-8-sig")
ast.parse(source)

print("PASS: Candidate Python syntax")

spec = importlib.util.spec_from_file_location(
    "wccr_admin_identity_candidate",
    candidate,
)

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

db = sqlite3.connect(":memory:")
db.execute("PRAGMA foreign_keys=ON")

db.executescript("""
CREATE TABLE user (
    id INTEGER PRIMARY KEY,
    role TEXT NOT NULL,
    employee_time_tracking_enabled INTEGER NOT NULL
);

CREATE TABLE erp_access_override (
    user_id INTEGER NOT NULL,
    permission_code TEXT NOT NULL,
    effect TEXT NOT NULL
);

INSERT INTO user VALUES (101, 'admin', 1);
INSERT INTO user VALUES (102, 'user', 1);
INSERT INTO user VALUES (103, 'user', 1);
INSERT INTO user VALUES (104, 'user', 1);
""")

db.commit()
db.execute("BEGIN IMMEDIATE")

permission = "erp.attendance.terminal.admin_access"

assert permission in module.PERMISSION_CODES
assert permission in module.ERP_PERMISSION_INDEX

print("PASS: Actual permission registry integration")

db.execute(
    "INSERT INTO erp_access_override VALUES (?, ?, ?)",
    (101, permission, "ALLOW"),
)

db.execute(
    "INSERT INTO erp_access_override VALUES (?, ?, ?)",
    (102, permission, "ALLOW"),
)

db.execute(
    "INSERT INTO erp_access_override VALUES (?, ?, ?)",
    (104, permission, "DENY"),
)

active = {101, 102, 103, 104}

bindings = {
    10: 101,
    11: 101,
    20: 102,
    30: 103,
    40: 104,
}

def resolve(connection, terminal_uid, fingerprint_id):

    assert connection is db

    if terminal_uid != "TEST-TERMINAL":
        return None

    return bindings.get(fingerprint_id)


def authenticate(fingerprint_id, terminal="TEST-TERMINAL"):

    return module.resolve_admin_identity(
        db,
        terminal_uid=terminal,
        fingerprint_id=fingerprint_id,
        account_active=lambda uid: uid in active,
    )


def reject(callback, message):

    try:
        callback()

    except module.AdminIdentityRejected:
        print("PASS:", message)
        return

    raise AssertionError(message)


with patch.object(
    module,
    "resolve_fingerprint",
    side_effect=resolve,
):

    assert authenticate(10)["user_id"] == 101
    assert authenticate(11)["user_id"] == 101

    print("PASS: Both fingers resolve the same ERP account")

    assert authenticate(20)["user_id"] == 102

    print("PASS: Ordinary user with delegated permission")

    reject(
        lambda: authenticate(30),
        "Employee without permission rejected",
    )

    reject(
        lambda: authenticate(40),
        "Explicit DENY rejected",
    )

    reject(
        lambda: authenticate(999),
        "Unknown fingerprint rejected",
    )

    reject(
        lambda: authenticate(10, "OTHER-TERMINAL"),
        "Wrong terminal rejected",
    )

    reject(
        lambda: authenticate(True),
        "Invalid fingerprint type rejected",
    )

    active.remove(102)

    reject(
        lambda: authenticate(20),
        "Inactive account rejected",
    )

    active.add(102)

    db.execute(
        """
        DELETE FROM erp_access_override
        WHERE user_id=? AND permission_code=?
        """,
        (102, permission),
    )

    reject(
        lambda: authenticate(20),
        "Permission revocation takes effect immediately",
    )

    assert authenticate(10)["user_id"] == 101

    print("PASS: Other authorized employee unaffected")

db.rollback()
db.close()

print("ISOLATED DATABASE: MEMORY ONLY")
print("FINGERPRINT RESOLVER: MOCKED")
print("ERP AUTHORIZATION BRIDGE: ACTUAL")
print("CORE IDENTITY TESTS: PASS")