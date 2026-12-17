import sys
import ast
import time
import uuid
import sqlite3
import importlib.util
import logging

from pathlib import Path
from unittest.mock import patch

root = Path(sys.argv[1])
stage = Path(sys.argv[2])
fixture_path = Path(sys.argv[3])

sys.path.insert(0, str(root))

logging.basicConfig(level=logging.INFO)

from services import terminal_employee_delete_approval_v1 as approval
from services import terminal_employee_delete_persistence_v1 as persistence
from services import terminal_employee_delete_intent_v1 as deletion
from services import terminal_employee_delete_scope_v1 as scope
from services import terminal_employee_delete_storage_v1 as storage
from services import terminal_employee_delete_dispatch_v1 as dispatch_module
from services import terminal_enrollment_intent_v1 as enrollment

from services.terminal_permission_registry_v1 import (
    required_permissions,
)


def check(condition, label):

    if not condition:
        raise AssertionError(label)

    print("PASS:", label, flush=True)


def load_candidate(name):

    full_name = "services." + name

    path = stage / "candidate" / (name + ".py")

    spec = importlib.util.spec_from_file_location(
        full_name,
        path,
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[full_name] = module

    spec.loader.exec_module(module)

    import services

    setattr(services, name, module)

    return module


continuation = load_candidate(
    "terminal_admin_replacement_continuation_v1"
)

router = load_candidate(
    "terminal_employee_delete_router_v1"
)

check(
    router.dispatch_employee_delete
    is dispatch_module.dispatch_employee_delete,
    "Actual production dispatch connected",
)

from services import terminal_employee_delete_confirmation_v1 as confirmation
from services import terminal_employee_delete_recovery_v1 as recovery

check(
    router.complete_employee_delete
    is confirmation.complete_employee_delete,
    "Actual employee confirmation connected",
)

check(
    router.reconcile_employee_delete
    is recovery.reconcile_employee_delete,
    "Actual employee reconciliation connected",
)

check(
    continuation.EnrollmentIntentService
    is enrollment.EnrollmentIntentService,
    "Actual enrollment service connected",
)


# ============================================================
# VERIFIED D.6 FIX1 SQLITE FIXTURE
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
    "Maintenance timestamp extension",
)

fixture = fixture.replace(old, new, 1)

exec(
    compile(fixture, "<verified_fixture>", "exec"),
    globals(),
)

check(
    db.execute("PRAGMA database_list").fetchone()[2] == "",
    "Database is isolated SQLite memory",
)

check(
    not db.in_transaction,
    "Fixture transaction completed",
)


# Extend isolated schema for actual confirmation and
# actual enrollment intent service.

db.execute("BEGIN")

db.execute("""
ALTER TABLE wccr_terminal_fingerprint_v1
ADD COLUMN revoked_at TEXT
""")

db.execute("""
ALTER TABLE wccr_terminal_fingerprint_v1
ADD COLUMN created_by INTEGER
""")

db.execute("""
UPDATE wccr_terminal_fingerprint_v1
SET created_by=101
""")

db.execute("""
CREATE TABLE wccr_terminal_audit_v1 (
    id INTEGER PRIMARY KEY,
    terminal_id INTEGER NOT NULL,
    actor_user_id INTEGER,
    target_user_id INTEGER,
    action TEXT NOT NULL,
    reason TEXT,
    created_at TEXT NOT NULL
)
""")

db.execute("""
DROP TABLE wccr_terminal_enrollment_intent_v1
""")

enrollment.install_schema(db)

continuation.install_schema(db)

# WCCR D8A FIX1:
# Install the actual production recovery schema
# exclusively in the isolated SQLite fixture.

from services import terminal_maintenance_recovery_v1 as maintenance_recovery

check(
    db.execute("PRAGMA database_list").fetchone()[2] == "",
    "Recovery schema target is isolated memory",
)

check(
    db.in_transaction,
    "Recovery schema transaction active",
)

for statement in (
    maintenance_recovery.RECOVERY_SCHEMA,
    maintenance_recovery.RECOVERY_INSERT_GUARD,
    maintenance_recovery.RECOVERY_UPDATE_GUARD,
    maintenance_recovery.RECOVERY_DELETE_GUARD,
):
    db.execute(statement)

# Install the real recovery-aware state transition guard.
# The D.6 fixture uses a reduced approval schema.

db.execute(
    "DROP TRIGGER IF EXISTS wccr_maint_state_guard_v1"
)

db.execute(
    maintenance_recovery.STATE_GUARD_V2
)

check(
    db.execute(
        "SELECT COUNT(*) FROM sqlite_master "
        "WHERE type='table' AND name=?",
        (maintenance_recovery.RECOVERY_TABLE,),
    ).fetchone()[0] == 1,
    "Actual maintenance recovery receipt schema",
)

for trigger in (
    "wccr_maint_recovery_insert_guard_v1",
    "wccr_maint_recovery_update_guard_v1",
    "wccr_maint_recovery_delete_guard_v1",
    "wccr_maint_state_guard_v1",
):
    check(
        db.execute(
            "SELECT COUNT(*) FROM sqlite_master "
            "WHERE type='trigger' AND name=?",
            (trigger,),
        ).fetchone()[0] == 1,
        "Actual recovery trigger: " + trigger,
    )

db.commit()

check(
    not db.in_transaction,
    "Actual enrollment and continuation schemas installed",
)


# ============================================================
# TEST HELPERS
# ============================================================

def approval_row(approval_id):

    return dispatch_module.load(
        db,
        approval_id,
    )


def signed_context(approval_id, action):

    row = approval_row(approval_id)

    timestamp = int(time.time())

    return {
        "terminal_id": row["terminal_id"],
        "scanner_uid": row["scanner_uid"],
        "key_id": row["key_id"],
        "action": action,
        "accepted_at": timestamp,
        "issued_at": timestamp,
    }


def deny_technical(actor, terminal, action):
    return False


def allow_technical(actor, terminal, action):

    return (
        actor == 101
        and terminal == 1
        and action == "delete_one"
    )


def technical_authorization(connection, actor_id):
    return allow_technical


def prepare(operation="reregister", native=True):

    global now

    now = int(time.time())

    intent_id, snapshot_id = make_intent(
        operation=operation,
        native=native,
    )

    if native:

        result = promote(snapshot_id)

    else:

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

    approval_id = result["approval_id"]

    command = router.dispatch(
        db,
        approval_id=approval_id,
        context=signed_context(
            approval_id,
            "MAINTENANCE_DISPATCH",
        ),
        physical_inventory=(10,11,12,99),
        authorize=(
            deny_technical
            if native
            else allow_technical
        ),
    )

    check(
        command["target_id"] == 10,
        "Actual selected fingerprint dispatched",
    )

    check(
        approval_row(approval_id)["state"] == "dispatched",
        "Approval dispatched",
    )

    return intent_id, approval_id


def complete(approval_id, inventory=(11,12,99)):

    return router.complete(
        db,
        approval_id=approval_id,
        context=signed_context(
            approval_id,
            "MAINTENANCE_CONFIRM",
        ),
        physical_inventory=inventory,
    )


def reconcile(approval_id, inventory=(11,12,99)):

    return router.reconcile(
        db,
        approval_id=approval_id,
        context=signed_context(
            approval_id,
            "MAINTENANCE_RECONCILE",
        ),
        physical_inventory=inventory,
    )


def enrollment_rows():

    return db.execute("""
        SELECT id,terminal_id,actor_id,user_id,
               finger_slot,state
        FROM wccr_terminal_enrollment_intent_v1
        ORDER BY id
    """).fetchall()


def continuation_rows():

    return db.execute(
        "SELECT * FROM " + continuation.TABLE
    ).fetchall()


def assert_completed(approval_id):

    check(
        approval_row(approval_id)["state"] == "completed",
        "Physical deletion completion persisted",
    )

    row = db.execute("""
        SELECT state,revoked_at
        FROM wccr_terminal_fingerprint_v1
        WHERE id=301
    """).fetchone()

    check(
        row[0] == "revoked"
        and row[1] is not None,
        "Exact employee binding revoked",
    )

    check(
        db.execute("""
            SELECT COUNT(*)
            FROM wccr_terminal_fingerprint_v1
            WHERE id IN (302,303)
              AND state='active'
        """).fetchone()[0] == 2,
        "Other fingerprints preserved",
    )

    check(
        db.execute("""
            SELECT COUNT(*)
            FROM wccr_terminal_audit_v1
            WHERE action='employee_fingerprint_deleted'
              AND actor_user_id=101
              AND target_user_id=201
        """).fetchone()[0] == 1,
        "Exactly one employee deletion audit",
    )


def assert_no_enrollment():

    check(
        enrollment_rows() == [],
        "No enrollment intent",
    )

    check(
        continuation_rows() == [],
        "No replacement continuation",
    )


def assert_replacement(intent_id, approval_id):

    rows = enrollment_rows()

    check(
        len(rows) == 1,
        "Exactly one enrollment intent",
    )

    row = rows[0]

    check(
        row[1:] == (1,101,201,1,"queued"),
        "Exact terminal, actor, employee and slot",
    )

    link = continuation.existing_continuation(
        db,
        intent_id,
    )

    check(
        link is not None
        and link["approval_id"] == approval_id
        and link["enrollment_intent_id"] == row[0]
        and link["binding_id"] == 301,
        "Durable replacement identity",
    )


def rollback_case():

    db.rollback()

    check(
        not db.in_transaction,
        "Caller rollback completed",
    )

    check(
        db.execute("""
            SELECT COUNT(*)
            FROM wccr_terminal_fingerprint_v1
            WHERE state='active'
        """).fetchone()[0] == 3,
        "Fixture restored",
    )

    assert_no_enrollment()

    check(
        db.execute("""
            SELECT COUNT(*)
            FROM wccr_terminal_audit_v1
        """).fetchone()[0] == 0,
        "Audit rollback verified",
    )


# ============================================================
# CORE 1: DELETE DOES NOT START ENROLLMENT
# ============================================================

print("\nCORE 1: NATIVE DELETE")

db.execute("BEGIN")

intent_id, approval_id = prepare(
    operation="delete",
)

result = complete(approval_id)

check(
    result["state"] == "completed",
    "Delete confirmation response",
)

assert_completed(approval_id)
assert_no_enrollment()

rollback_case()


# ============================================================
# CORE 2: REAL REPLACEMENT CONTINUATION
# ============================================================

print("\nCORE 2: NATIVE RE-REGISTER")

db.execute("BEGIN")

intent_id, approval_id = prepare()

result = complete(approval_id)

check(
    result["state"] == "completed",
    "Original completion response preserved",
)

assert_completed(approval_id)
assert_replacement(intent_id, approval_id)

before = enrollment_rows()

result = reconcile(approval_id)

check(
    result["state"] == "completed",
    "Repeated reconciliation",
)

check(
    enrollment_rows() == before,
    "Duplicate enrollment prevented",
)

assert_completed(approval_id)
assert_replacement(intent_id, approval_id)

rollback_case()


# ============================================================
# CORE 3: RECOVERY AFTER INCORRECT INVENTORY
# ============================================================

print("\nCORE 3: RECOVERY AND RECONCILIATION")

db.execute("BEGIN")

intent_id, approval_id = prepare()

result = complete(
    approval_id,
    inventory=(10,11,12,99),
)

check(
    result["state"] == "recovery_required",
    "Unconfirmed deletion enters recovery",
)

check(
    db.execute("""
        SELECT state
        FROM wccr_terminal_fingerprint_v1
        WHERE id=301
    """).fetchone()[0] == "active",
    "Unconfirmed binding remains active",
)

assert_no_enrollment()

result = reconcile(approval_id)

check(
    result["state"] == "completed",
    "Verified reconciliation completed",
)

assert_completed(approval_id)
assert_replacement(intent_id, approval_id)

rollback_case()


# ============================================================
# CORE 4: PERMISSIONS REVOKED AFTER DISPATCH
# ============================================================

print("\nCORE 4: PERMISSION REVOCATION")

for permission in (
    "terminal_admin_access",
    "revoke",
    "enroll",
    "replace",
):

    db.execute("BEGIN")

    intent_id, approval_id = prepare()

    grant(permission, "DENY")

    result = complete(approval_id)

    check(
        result["state"] == "completed",
        "Deletion preserved after DENY: " + permission,
    )

    assert_completed(approval_id)
    assert_no_enrollment()

    rollback_case()


# ============================================================
# CORE 5: FAILURE AFTER REAL ENROLLMENT INSERT
# ============================================================

print("\nCORE 5: CONTINUATION ATOMICITY")

db.execute("BEGIN")

intent_id, approval_id = prepare()

real_create = enrollment.EnrollmentIntentService.create


def failing_create(self, *args, **kwargs):

    result = real_create(
        self,
        *args,
        **kwargs,
    )

    check(
        result["state"] == "queued",
        "Real enrollment inserted before injected failure",
    )

    check(
        len(enrollment_rows()) == 1,
        "Enrollment insert visible inside transaction",
    )

    raise RuntimeError(
        "WCCR_TEST_INJECTED_CONTINUATION_FAILURE"
    )


with patch.object(
    enrollment.EnrollmentIntentService,
    "create",
    failing_create,
):

    result = complete(approval_id)

check(
    result["state"] == "completed",
    "Completion survives enrollment exception",
)

assert_completed(approval_id)
assert_no_enrollment()

# A fresh signed reconciliation can safely retry
# the continuation within its permitted time window.

result = reconcile(approval_id)

check(
    result["state"] == "completed",
    "Reconciliation retry succeeds",
)

assert_replacement(intent_id, approval_id)

rollback_case()


# ============================================================
# CORE 6: LEGACY REASON IS NOT NATIVE AUTHORIZATION
# ============================================================

print("\nCORE 6: LEGACY COMPATIBILITY")

db.execute("BEGIN")

intent_id, approval_id = prepare(
    operation="reregister",
    native=False,
)

check(
    scope.load_scope(db,intent_id) is None,
    "Legacy intent has no native scope",
)

result = complete(approval_id)

check(
    result["state"] == "completed",
    "Legacy employee deletion completed",
)

assert_completed(approval_id)
assert_no_enrollment()

rollback_case()


# ============================================================
# CORE 7: SIGNED CONTEXT SUBSTITUTION
# ============================================================

print("\nCORE 7: CONTEXT VALIDATION")

db.execute("BEGIN")

intent_id, approval_id = prepare()

for field, value in (
    ("terminal_id",2),
    ("scanner_uid","02:00:00:00:00:02"),
    ("key_id",str(uuid.uuid4())),
    ("action","MAINTENANCE_DISPATCH"),
):

    context = signed_context(
        approval_id,
        "MAINTENANCE_CONFIRM",
    )

    context[field] = value

    before = db.total_changes

    try:

        router.complete(
            db,
            approval_id=approval_id,
            context=context,
            physical_inventory=(11,12,99),
        )

    except (
        ValueError,
        PermissionError,
        RuntimeError,
        TypeError,
    ):

        check(
            db.total_changes == before,
            "Context rejected without writes: " + field,
        )

    else:

        raise AssertionError(
            "Invalid context accepted: " + field
        )

    check(
        approval_row(approval_id)["state"] == "dispatched",
        "Original approval preserved",
    )

assert_no_enrollment()

rollback_case()


# ============================================================
# CORE 8: REAL COMMIT AND IDEMPOTENCY
# ============================================================

print("\nCORE 8: COMMIT AND IDEMPOTENCY")

db.execute("BEGIN")

intent_id, approval_id = prepare()

complete(approval_id)

assert_completed(approval_id)
assert_replacement(intent_id, approval_id)

db.commit()

db.execute("BEGIN")

assert_completed(approval_id)
assert_replacement(intent_id, approval_id)

before = enrollment_rows()

reconcile(approval_id)

check(
    enrollment_rows() == before,
    "No duplicate after committed replacement",
)

assert_completed(approval_id)

db.commit()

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

check(
    not db.in_transaction,
    "No leaked transaction",
)

db.close()

print("=" * 76)
print("ACTUAL CONFIRMATION: PASS")
print("ACTUAL RECONCILIATION: PASS")
print("ACTUAL ENROLLMENT SERVICE: PASS")
print("NATIVE SCOPE: PASS")
print("DELEGATED PERMISSIONS: PASS")
print("CONTINUATION ROLLBACK: PASS")
print("COMMITTED IDEMPOTENCY: PASS")
print("LEGACY COMPATIBILITY: PASS")
print("DATABASE: ISOLATED MEMORY ONLY")
print("D8A CORE RUNTIME TESTS: PASS")
print("=" * 76)