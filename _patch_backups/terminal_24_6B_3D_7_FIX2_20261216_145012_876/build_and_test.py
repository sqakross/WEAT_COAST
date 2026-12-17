import ast
import sys
import time
import uuid
import sqlite3
import importlib.util

from pathlib import Path
from unittest.mock import patch

root = Path(sys.argv[1])
stage = Path(sys.argv[2])
fixture_path = Path(sys.argv[3])

sys.path.insert(0, str(root))

name = "terminal_employee_delete_dispatch_v1"

backup = stage / (name + ".py.original")
candidate = stage / (name + ".py")


def check(condition, label):
    if not condition:
        raise AssertionError(label)
    print("PASS:", label, flush=True)


original = backup.read_text(encoding="utf-8-sig")

check(
    "WCCR_NATIVE_DISPATCH_SCOPE_V1" not in original,
    "Patch not previously installed",
)

helper = '''
def native_dispatch_authorization(
    db, approval, employee, legacy_authorize
):
    # WCCR_NATIVE_DISPATCH_SCOPE_V1

    transaction(db)

    from services.terminal_employee_delete_intent_v1 import (
        TABLE as INTENT_TABLE,
    )

    from services.terminal_employee_delete_scope_v1 import (
        TABLE as SCOPE_TABLE,
        load_scope,
        require_matching_intent,
        authorize_intent,
    )

    tables = {
        row[0]
        for row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }

    if SCOPE_TABLE not in tables:
        return legacy_authorize

    require(
        INTENT_TABLE in tables,
        "Native scope schema incomplete"
    )

    rows = db.execute(
        f"""
        SELECT intent_id
        FROM {INTENT_TABLE}
        WHERE approval_id=?
        """,
        (approval["approval_id"],)
    ).fetchall()

    require(
        len(rows) <= 1,
        "Ambiguous employee delete intent"
    )

    if not rows:
        return legacy_authorize

    intent_id = rows[0][0]

    scope = load_scope(db, intent_id)

    if scope is None:
        return legacy_authorize

    intent = require_matching_intent(db, scope)

    require(
        intent["state"] == "approved"
        and intent["approval_id"] == approval["approval_id"]
        and approval["state"] == "approved"
        and approval["action"] == "delete_one"
        and approval["reason"] == intent["reason"],
        "Native dispatch intent mismatch"
    )

    expected = {
        "actor_id": approval["actor_id"],
        "terminal_id": approval["terminal_id"],
        "target_id": approval["target_id"],
        "user_id": employee["user_id"],
        "finger_slot": employee["finger_slot"],
        "binding_id": employee["binding_id"],
        "binding_verified_at": employee["binding_verified_at"],
    }

    for field, value in expected.items():

        require(
            type(scope[field]) is type(value)
            and scope[field] == value,
            "Native dispatch scope mismatch: " + field
        )

    require_active_binding(db, approval, employee)

    import time

    require(
        approval["created_at"]
        <= int(time.time())
        < approval["expires_at"],
        "Native approval expired"
    )

    def account_active(uid):
        return db.execute(
            'SELECT 1 FROM "user" WHERE id=?',
            (uid,)
        ).fetchone() is not None

    return authorize_intent(
        db,
        intent_id=intent_id,
        account_active=account_active,
    )


'''

anchor = "def dispatch_employee_delete("

check(
    original.count(anchor) == 1,
    "Unique dispatch function",
)

source = original.replace(
    anchor,
    helper + anchor,
    1,
)

old = """    authorize_actor(
        authorize,
        approval["actor_id"],"""

new = """    authorize = native_dispatch_authorization(
        db, approval, employee, authorize
    )

    authorize_actor(
        authorize,
        approval["actor_id"],"""

check(
    source.count(old) == 1,
    "Unique dispatch authorization anchor",
)

source = source.replace(old, new, 1)

ast.parse(source)

candidate.write_text(
    source,
    encoding="utf-8",
)

check(True, "Candidate syntax")

old_functions = {
    n.name: ast.dump(n)
    for n in ast.parse(original).body
    if isinstance(n, ast.FunctionDef)
}

new_functions = {
    n.name: ast.dump(n)
    for n in ast.parse(source).body
    if isinstance(n, ast.FunctionDef)
}

for function, body in old_functions.items():

    if function == "dispatch_employee_delete":
        continue

    check(
        new_functions[function] == body,
        "Original function preserved: " + function,
    )


# ============================================================
# ACTUAL MODULES AND VERIFIED ISOLATED FIXTURE
# ============================================================

fixture = fixture_path.read_text(
    encoding="utf-8-sig"
)

start = "# ISOLATED SQLITE FIXTURE"
end = "# CORE 1: EXACT NATIVE AUTHORIZATION"

check(
    fixture.count(start) == 1
    and fixture.count(end) == 1,
    "Verified fixture boundaries",
)

fixture = fixture.split(start, 1)[1]
fixture = fixture.split(end, 1)[0]

fixture = fixture[
    fixture.index('db = sqlite3.connect(":memory:")'):
]

old = """    completed_at INTEGER
);"""

new = """    completed_at INTEGER,
    dispatched_at INTEGER
);"""

check(
    fixture.count(old) == 1,
    "Approval dispatch fixture extension",
)

fixture = fixture.replace(old, new, 1)

from services import terminal_employee_delete_approval_v1 as approval
from services import terminal_employee_delete_persistence_v1 as persistence
from services import terminal_employee_delete_intent_v1 as deletion
from services import terminal_employee_delete_scope_v1 as scope
from services import terminal_employee_delete_storage_v1 as storage

from services.terminal_permission_registry_v1 import (
    required_permissions,
)

module_name = "services." + name

spec = importlib.util.spec_from_file_location(
    module_name,
    candidate,
)

dispatch_module = importlib.util.module_from_spec(spec)

sys.modules[module_name] = dispatch_module

spec.loader.exec_module(dispatch_module)

from services import terminal_employee_delete_router_v1 as router

check(
    router.dispatch_employee_delete
    is dispatch_module.dispatch_employee_delete,
    "Actual router connected to candidate",
)

exec(
    compile(fixture, "<verified_fixture>", "exec"),
    globals(),
)


def deny_technical(actor, terminal, action):
    return False


def allow_technical(actor, terminal, action):
    return (
        actor == 101
        and terminal == 1
        and action == "delete_one"
    )


def approval_row(result):

    return dispatch_module.load(
        db,
        result["approval_id"],
    )


def context_for(result):

    row = approval_row(result)

    return {
        "terminal_id": row["terminal_id"],
        "scanner_uid": row["scanner_uid"],
        "key_id": row["key_id"],
        "action": "MAINTENANCE_DISPATCH",
        "accepted_at": int(time.time()),
    }


def send(
    result,
    authorize=deny_technical,
    inventory=(10,11,12,99),
    context=None,
):

    return router.dispatch(
        db,
        approval_id=result["approval_id"],
        context=(
            context_for(result)
            if context is None
            else context
        ),
        physical_inventory=inventory,
        authorize=authorize,
    )


def reject(result, operation, label):

    before = approval_row(result)
    before_changes = db.total_changes

    try:
        operation()

    except (
        ValueError,
        TypeError,
        PermissionError,
        RuntimeError,
    ):

        check(
            approval_row(result) == before,
            label + " - approval unchanged",
        )

        check(
            db.total_changes == before_changes,
            label + " - no writes",
        )

        return

    raise AssertionError(label)


# ============================================================
# CORE 1: NATIVE DISPATCH THROUGH ACTUAL ROUTER
# ============================================================

db.execute("BEGIN")

intent_id, snapshot_id = make_intent()

result = promote(snapshot_id)

check(
    approval_row(result)["state"] == "approved",
    "Native approval ready",
)

grant("revoke", "DENY")

reject(
    result,
    lambda: send(result),
    "Permission revoked before dispatch",
)

grant("revoke")

for field, value in (
    ("terminal_id", 2),
    ("scanner_uid", "02:00:00:00:00:02"),
    ("key_id", str(uuid.uuid4())),
    ("action", "MAINTENANCE_CONFIRM"),
):

    context = context_for(result)
    context[field] = value

    reject(
        result,
        lambda ctx=context: send(
            result, context=ctx
        ),
        "Signed context substitution: " + field,
    )

context = context_for(result)
context["accepted_at"] = approval_row(result)["expires_at"]

reject(
    result,
    lambda: send(result, context=context),
    "Expired dispatch context",
)

reject(
    result,
    lambda: send(
        result,
        inventory=(10,11,12,98),
    ),
    "Changed physical inventory",
)

db.execute("""
UPDATE wccr_terminal_fingerprint_v1
SET verified_at='changed'
WHERE id=301
""")

reject(
    result,
    lambda: send(result),
    "Changed active binding",
)

db.execute("""
UPDATE wccr_terminal_fingerprint_v1
SET verified_at='2026-12-16T12:00:00'
WHERE id=301
""")

row = approval_row(result)

employee = dispatch_module.load_employee_identity(
    db,
    result["approval_id"],
)

for field, value in (
    ("user_id",202),
    ("finger_slot",2),
    ("binding_id",302),
    ("binding_verified_at","changed"),
):

    altered = dict(employee)
    altered[field] = value

    reject(
        result,
        lambda e=altered:
            dispatch_module.native_dispatch_authorization(
                db,
                row,
                e,
                deny_technical,
            ),
        "Sidecar substitution: " + field,
    )

altered = dict(row)
altered["actor_id"] = 102

reject(
    result,
    lambda:
        dispatch_module.native_dispatch_authorization(
            db,
            altered,
            employee,
            deny_technical,
        ),
    "Native actor substitution",
)

altered = dict(row)
altered["action"] = "delete_all"

reject(
    result,
    lambda:
        dispatch_module.native_dispatch_authorization(
            db,
            altered,
            employee,
            allow_technical,
        ),
    "Native Clear All forbidden",
)

command = send(result)

check(
    command["action"] == "delete_one"
    and command["target_id"] == 10
    and command["terminal_id"] == 1,
    "Exact delegated physical command",
)

check(
    set(command["before"]) == {10,11,12,99}
    and set(command["expected_after"]) == {11,12,99},
    "Only selected fingerprint removed from plan",
)

check(
    approval_row(result)["state"] == "dispatched",
    "Approval consumed",
)

reject(
    result,
    lambda: send(result),
    "Duplicate dispatch",
)

check(
    db.execute("""
        SELECT COUNT(*)
        FROM wccr_terminal_fingerprint_v1
        WHERE state='active'
    """).fetchone()[0] == 3,
    "Database bindings remain active until confirmation",
)

db.rollback()

check(
    counts() == (0,0,0,0),
    "Complete caller rollback",
)


# ============================================================
# CORE 2: REPLACEMENT PERMISSIONS
# ============================================================

db.execute("BEGIN")

intent_id, snapshot_id = make_intent(
    operation="reregister",
)

result = promote(snapshot_id)

grant("replace", "DENY")

reject(
    result,
    lambda: send(result),
    "Replacement permission revoked",
)

grant("replace")

command = send(result)

check(
    command["target_id"] == 10
    and approval_row(result)["state"] == "dispatched",
    "Authorized replacement dispatch",
)

db.rollback()


# ============================================================
# CORE 3: LEGACY TECHNICAL AUTHORIZATION
# ============================================================

db.execute("BEGIN")

intent_id, snapshot_id = make_intent(
    native=False,
    operation="reregister",
)


def technical_authorization(connection, actor_id):
    return allow_technical


with patch.object(
    deletion,
    "authorization",
    technical_authorization,
), patch.object(
    approval,
    "authorization",
    technical_authorization,
):

    result = promote(snapshot_id)

check(
    scope.load_scope(db,intent_id) is None,
    "Legacy intent has no native scope",
)

reject(
    result,
    lambda: send(result),
    "Legacy reason cannot bypass authorization",
)

command = send(
    result,
    authorize=allow_technical,
)

check(
    command["target_id"] == 10
    and approval_row(result)["state"] == "dispatched",
    "Legacy technical dispatch preserved",
)

db.rollback()


# ============================================================
# CORE 4: INTEGRITY
# ============================================================

check(
    db.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0] == "ok",
    "SQLite integrity",
)

check(
    db.execute(
        "PRAGMA foreign_key_check"
    ).fetchall() == [],
    "SQLite foreign keys",
)

db.close()

print("=" * 76)
print("ACTUAL EMPLOYEE DISPATCH: VERIFIED")
print("ACTUAL EMPLOYEE ROUTER: VERIFIED")
print("ACTUAL ERP PERMISSION ADAPTER: VERIFIED")
print("SIGNED CONTEXT VALIDATOR: VERIFIED")
print("DATABASE: ISOLATED MEMORY ONLY")
print("PHYSICAL SCANNER: NOT ACCESSED")
print("NATIVE DISPATCH FIX2 CORE TESTS: PASS")
print("=" * 76)