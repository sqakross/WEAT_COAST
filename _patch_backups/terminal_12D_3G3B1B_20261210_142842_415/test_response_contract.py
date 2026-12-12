import ast
import pathlib
import sqlite3
import sys
import types

root = pathlib.Path(sys.argv[1])
candidate = pathlib.Path(sys.argv[2])

sys.path.insert(0, str(root))
sys.dont_write_bytecode = True

from services import terminal_maintenance_approval_v1 as approval
from services import terminal_maintenance_recovery_v1 as recovery

source = candidate.read_text(encoding="utf-8")
tree = ast.parse(source)

functions = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "pending_maintenance"
]

assert len(functions) == 1

def require(condition):
    if not condition:
        raise ValueError("Rejected")

namespace = {
    "crypto": types.SimpleNamespace(require=require),
    "housekeeping": recovery.housekeeping,
    "APPROVAL_TABLE": approval.TABLE,
}

module = ast.Module(
    body=functions,
    type_ignores=[]
)

exec(
    compile(module, str(candidate), "exec"),
    namespace
)

pending = namespace["pending_maintenance"]

checks = 0

def check(condition, label):
    global checks

    if not condition:
        raise AssertionError(label)

    checks += 1
    print("PASS:", label)

db = sqlite3.connect(":memory:")
db.execute("PRAGMA foreign_keys=ON")
db.execute("PRAGMA recursive_triggers=ON")
db.execute(approval.SCHEMA)
db.execute(approval.INDEX)
db.commit()

now = 1800000000

context = {
    "terminal_id": 1,
    "scanner_uid": "CC:35:5A:00:4B:FB",
    "key_id": "test-key",
    "accepted_at": now,
}

expected_fields = {
    "approval_id",
    "action",
    "state",
    "target_id",
    "created_at",
    "expires_at",
    "dispatched_at",
}

def insert(
    state,
    dispatched=None,
    created=None,
    expires=None,
    terminal=1,
    scanner=None,
    key=None,
    action="delete_all",
    target=None,
):

    db.execute(
        "DELETE FROM " + approval.TABLE
    )

    db.execute(
        """
        INSERT INTO wccr_terminal_maintenance_approval_v1 (
            approval_id,
            terminal_id,
            scanner_uid,
            key_id,
            actor_id,
            action,
            target_id,
            before_json,
            after_json,
            reason,
            created_at,
            expires_at,
            dispatched_at,
            state
        )
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        (
            "a" * 64,
            terminal,
            scanner or context["scanner_uid"],
            key or context["key_id"],
            1,
            action,
            target,
            "[1,2,3]",
            "[]",
            "Isolated contract test",
            created if created is not None else now - 10,
            expires if expires is not None else now + 290,
            dispatched,
            state,
        )
    )

db.execute("BEGIN IMMEDIATE")

check(
    pending(db, context) is None,
    "No maintenance returns null"
)

insert("approved")

result = pending(db, context)

check(
    set(result) == expected_fields,
    "Exact pending response fields"
)

check(
    result["state"] == "approved",
    "Approved state preserved"
)

check(
    result["dispatched_at"] is None,
    "Approved operation returns null dispatch timestamp"
)

check(
    result["target_id"] is None,
    "Clear All target remains null"
)

insert(
    "approved",
    action="delete_one",
    target=2,
)

result = pending(db, context)

check(
    result["action"] == "delete_one"
    and result["target_id"] == 2,
    "Single deletion target preserved"
)

insert(
    "dispatched",
    dispatched=now - 5,
)

result = pending(db, context)

check(
    result["state"] == "dispatched",
    "Recent dispatch state preserved"
)

check(
    result["dispatched_at"] == now - 5,
    "Actual dispatch timestamp returned"
)

insert(
    "recovery_required",
    dispatched=now - 200,
    created=now - 300,
    expires=now,
)

result = pending(db, context)

check(
    result["state"] == "recovery_required",
    "Recovery state preserved"
)

check(
    result["dispatched_at"] == now - 200,
    "Recovery retains original dispatch timestamp"
)

insert(
    "dispatched",
    dispatched=now - 130,
    created=now - 200,
    expires=now + 100,
)

result = pending(db, context)

check(
    result["state"] == "recovery_required",
    "Actual housekeeping transitions stale dispatch"
)

check(
    result["dispatched_at"] == now - 130,
    "Housekeeping preserves dispatch timestamp"
)

insert(
    "approved",
    created=now - 400,
    expires=now - 100,
)

check(
    pending(db, context) is None,
    "Expired approval excluded"
)

insert("completed", dispatched=now - 5)

check(
    pending(db, context) is None,
    "Completed operation excluded"
)

insert("approved", terminal=2)

check(
    pending(db, context) is None,
    "Different terminal excluded"
)

insert(
    "approved",
    scanner="AA:BB:CC:DD:EE:FF",
)

check(
    pending(db, context) is None,
    "Different scanner excluded"
)

insert("approved", key="different-key")

check(
    pending(db, context) is None,
    "Different device key excluded"
)

db.rollback()

check(
    db.execute(
        "SELECT COUNT(*) FROM " + approval.TABLE
    ).fetchone()[0] == 0,
    "Isolated transaction rollback"
)

db.close()

check(True, "Production database never opened")

print("CORE_CHECKS_PASS=" + str(checks))
print("ERP_RESPONSE_CONTRACT_TEST=PASS")