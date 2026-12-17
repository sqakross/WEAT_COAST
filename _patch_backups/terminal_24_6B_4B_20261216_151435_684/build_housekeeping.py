import ast
import hashlib
import importlib.util
import inspect
import sqlite3
import sys
import time
from pathlib import Path

root = Path(sys.argv[1])
stage = Path(sys.argv[2])
previous = Path(sys.argv[3])
previous_test = Path(sys.argv[4])

sys.path.insert(0, str(root))

services = root / "services"
candidate = stage / "candidate"

def check(condition, label):
    if not condition:
        raise AssertionError(label)
    print("PASS:", label, flush=True)

def digest(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()

protected = {
    "terminal_admin_employee_operations_v1.py":
        "61699C098C68274DA530A9F5743C2B06E9A2B56987231FDE9B1738AD1D1BFB3B",
    "terminal_admin_employee_catalog_v1.py":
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

safety_name = "terminal_admin_scanner_safety_v1.py"
safety_path = candidate / safety_name

check(
    digest(safety_path)
    == "48C0962F5364FC13A669496F765649B7ADE064B17394AA632B9F56291CDC5242",
    "B4 safety checkpoint",
)

check(
    previous_test.is_file(),
    "B4A integrated test available",
)

for path in candidate.glob("*.py"):
    check(
        digest(path)
        == digest(previous / "candidate" / path.name),
        "Original candidate preserved: " + path.name,
    )

from services import (
    terminal_employee_delete_intent_v1 as deletion,
)

from services import (
    terminal_maintenance_approval_v1 as maintenance,
)

check(
    tuple(inspect.signature(
        deletion.expire_waiting
    ).parameters)
    == ("db", "terminal_id", "now"),
    "Actual delete expiration contract",
)

print("ACTUAL DELETE EXPIRATION:")
print(inspect.getsource(deletion.expire_waiting))

# Inspect the installed maintenance implementation.
# Do not invent or bypass its state transitions.

maintenance_source = inspect.getsource(maintenance)
maintenance_tree = ast.parse(maintenance_source)

expiration_functions = []

for node in maintenance_tree.body:

    if not isinstance(node, ast.FunctionDef):
        continue

    body = ast.get_source_segment(
        maintenance_source, node
    )

    if (
        "expires_at" in body
        and "expired" in body
        and "UPDATE" in body.upper()
    ):
        expiration_functions.append(node.name)

        print("=" * 76)
        print("MAINTENANCE EXPIRATION FUNCTION:", node.name)
        print(body)

check(
    bool(expiration_functions),
    "Existing maintenance expiration implementation located",
)

# ============================================================
# TEST REAL DELETE EXPIRATION SERVICE
# ============================================================

db = sqlite3.connect(":memory:")

db.execute("PRAGMA foreign_keys=ON")
db.execute("PRAGMA recursive_triggers=ON")

db.executescript("""
CREATE TABLE wccr_terminal_fingerprint_v1 (
    id INTEGER PRIMARY KEY
);

CREATE TABLE wccr_terminal_inventory_request_v1 (
    request_id TEXT PRIMARY KEY
);

INSERT INTO wccr_terminal_fingerprint_v1
VALUES (301),(302),(303),(304);

INSERT INTO wccr_terminal_inventory_request_v1
VALUES ('request-1'),('request-2'),
       ('request-3'),('request-4');
""")

db.commit()
db.execute("BEGIN")

check(
    db.execute(
        "PRAGMA database_list"
    ).fetchone()[2] == "",
    "Isolated SQLite memory only",
)

deletion.install_schema(db)

now = int(time.time())

def insert_intent(
    intent_id,
    terminal_id,
    binding_id,
    request_id,
    created,
    state="waiting_inventory",
    approval_id=None,
    finished_at=None,
):
    db.execute(
        """
        INSERT INTO wccr_terminal_employee_delete_intent_v1 (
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
            state,
            approval_id,
            finished_at,
            error_code
        )
        VALUES (
            ?,?,101,201,?,
            '2026-12-16T12:00:00',
            1,10,?,
            'Isolated expiration test',
            ?,?,?,?,?,NULL
        )
        """,
        (
            intent_id,
            terminal_id,
            binding_id,
            request_id,
            created,
            created + 120,
            state,
            approval_id,
            finished_at,
        ),
    )

insert_intent(
    "expired-local",
    1, 301, "request-1",
    now - 120,
)

insert_intent(
    "expired-foreign",
    2, 302, "request-2",
    now - 121,
)

insert_intent(
    "fresh-local",
    3, 303, "request-3",
    now - 119,
)

insert_intent(
    "approved-local",
    1, 304, "request-4",
    now - 130,
    state="approved",
    approval_id="approval-test",
    finished_at=now - 100,
)

def state(intent_id):
    return deletion.get_intent(db, intent_id)

print("CORE 1: EXACT EXPIRATION BOUNDARY")

deletion.expire_waiting(db, 1, now)

check(
    state("expired-local")["state"] == "expired",
    "Waiting request expires at exact TTL",
)

check(
    state("expired-local")["finished_at"] == now,
    "Expiration timestamp recorded",
)

check(
    state("expired-local")["error_code"]
    == "INVENTORY_TIMEOUT",
    "Actual timeout reason recorded",
)

check(
    state("expired-foreign")["state"]
    == "waiting_inventory",
    "Other terminal unchanged",
)

check(
    state("approved-local")["state"] == "approved",
    "Approved intent not expired",
)

print("CORE 2: FRESH REQUEST")

deletion.expire_waiting(db, 3, now)

check(
    state("fresh-local")["state"]
    == "waiting_inventory",
    "Fresh request preserved",
)

print("CORE 3: IDEMPOTENCE")

before = state("expired-local")

deletion.expire_waiting(db, 1, now + 1)

check(
    state("expired-local") == before,
    "Repeated housekeeping does not rewrite history",
)

print("CORE 4: TRANSACTION ROLLBACK")

db.execute("SAVEPOINT expiration_test")

deletion.expire_waiting(db, 2, now)

check(
    state("expired-foreign")["state"] == "expired",
    "Second terminal expiration executed",
)

db.execute("ROLLBACK TO expiration_test")
db.execute("RELEASE expiration_test")

check(
    state("expired-foreign")["state"]
    == "waiting_inventory",
    "Expiration rolls back atomically",
)

check(
    db.in_transaction,
    "Caller owns transaction",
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

# ============================================================
# PREPARE SHARED HOUSEKEEPING ENTRY POINT
# ============================================================

source = safety_path.read_text(encoding="utf-8-sig")

check(
    "def expire_native_waiting(" not in source,
    "Housekeeping not previously added",
)

source += '''

# WCCR_NATIVE_EXPIRATION_HOUSEKEEPING_V1

def expire_native_waiting(connection, terminal_id):

    import time

    from services.terminal_employee_delete_intent_v1 import (
        expire_waiting,
    )

    require_transaction(connection)

    if not valid_id(terminal_id):
        raise PermissionError("Invalid terminal identity")

    if connection.execute(
        "PRAGMA recursive_triggers"
    ).fetchone()[0] != 1:
        raise PermissionError("Recursive triggers required")

    expire_waiting(
        connection,
        terminal_id,
        int(time.time()),
    )
'''

compile(source, safety_name, "exec")

safety_path.write_bytes(source.encode("utf-8"))

check(
    "def expire_native_waiting(" in source,
    "Shared expiration entry point prepared",
)

# Verify that no existing busy rule was relaxed.

old_tree = ast.parse(
    (previous / "candidate" / safety_name)
    .read_text(encoding="utf-8-sig")
)

new_tree = ast.parse(source)

check(
    len(new_tree.body) == len(old_tree.body) + 1,
    "Only one housekeeping function added",
)

for old, new in zip(old_tree.body, new_tree.body):
    check(
        ast.dump(old) == ast.dump(new),
        "Existing safety logic preserved",
    )

# ============================================================
# FINAL CHECKPOINTS
# ============================================================

for name, expected in protected.items():
    check(
        digest(services / name) == expected,
        "Production unchanged: " + name,
    )

for path in candidate.glob("*.py"):
    print("=" * 76)
    print("CANDIDATE:", path.name)
    print("SHA256:", digest(path))

print("=" * 76)
print("DELETE EXPIRATION CORE: PASS")
print("MAINTENANCE CONTRACT: LOCATED")
print("HOUSEKEEPING CANDIDATE: PREPARED")
print("MAINTENANCE TRANSITION TEST: PENDING")
print("PRODUCTION INSTALLATION: PENDING")
print("RESULT: B4B EXPIRATION STAGING PASS")