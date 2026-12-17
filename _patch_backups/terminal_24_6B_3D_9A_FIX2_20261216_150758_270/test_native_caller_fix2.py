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



# ============================================================
# D9A: ACTUAL NATIVE ADMIN CALLER
# ============================================================

from contextlib import ExitStack

operations = load_candidate(
    "terminal_admin_employee_operations_v1"
)

check(
    operations.queue_native_delete
    is deletion.queue_native_delete,
    "Actual native queue connected",
)

check(
    operations.TerminalErpBridge.__module__
    == "services.terminal_erp_bridge_v1",
    "Actual ERP permission bridge connected",
)

check(
    operations.employee_fingerprint_slots.__module__
    == "services.terminal_enrollment_admin_v1",
    "Actual fingerprint slot projection connected",
)

check(
    db.execute("PRAGMA database_list").fetchone()[2] == "",
    "Isolated SQLite only",
)


# Controlled authenticated-session boundary.
# No mock of ERP authorization or slot projection.

class SessionFixture:

    def __init__(self, actor=101):
        self.actor = actor

    def authorize(
        self,
        connection,
        *,
        context,
        session_token,
        account_active,
        activity=False,
    ):
        if (
            connection is not db
            or context != {"terminal_id": 1}
            or session_token != "verified-test-session"
            or activity is not False
            or account_active(self.actor) is not True
        ):
            raise operations.AdminIdentityRejected(
                "Invalid test session"
            )

        return {
            "user_id": self.actor,
            "terminal_id": 1,
        }


def active_account(uid):

    return db.execute(
        'SELECT 1 FROM "user" WHERE id=?',
        (uid,),
    ).fetchone() is not None


def invoke(
    operation,
    *,
    actor=101,
    user_id=201,
    slot=1,
    token="verified-test-session",
    context=None,
    active=active_account,
):

    fn = {
        "delete": operations.delete_fingerprint,
        "reregister": operations.reregister_fingerprint,
    }[operation]

    return fn(
        db,
        context=(
            {"terminal_id": 1}
            if context is None
            else context
        ),
        session_token=token,
        user_id=user_id,
        finger_slot=slot,
        account_active=active,
        sessions=SessionFixture(actor),
    )


# Reuse the actual inventory-provider fixture from D6.
# Replace only its entry into queue_native_delete with
# the actual D9 candidate operation.

def through_fixture(operation, **kwargs):

    import inspect

    check(
        db.in_transaction,
        "Caller transaction active",
    )

    check(
        db.execute(
            "PRAGMA database_list"
        ).fetchone()[2] == "",
        "Inventory fixture uses isolated SQLite",
    )

    request_id = str(uuid.uuid4())
    snapshot_id = str(uuid.uuid4())

    observed = []

    def request_inventory(
        connection,
        *,
        terminal_id,
        actor_id,
        now,
    ):

        check(
            connection is db,
            "Actual caller inventory connection",
        )

        check(
            terminal_id == 1 and actor_id == 101,
            "Exact inventory request identity",
        )

        check(
            type(now) is int,
            "Inventory request timestamp",
        )

        connection.execute(
            """
            INSERT INTO wccr_terminal_inventory_request_v1
            VALUES (?,?,?,?,?,?)
            """,
            (
                request_id,
                actor_id,
                terminal_id,
                now,
                None,
                None,
            ),
        )

        observed.append(now)

        return {
            "request_id": request_id,
            "actor_id": actor_id,
            "created_at": now,
        }

    def pending(
        connection,
        *,
        terminal_id,
        now,
    ):

        check(
            connection is db,
            "Pending inventory isolated connection",
        )

        return None

    queue_source = inspect.getsource(
        deletion._queue_delete
    )

    check(
        "request_inventory(" in queue_source,
        "Actual queue inventory provider contract",
    )

    check(
        callable(
            getattr(
                deletion,
                "request_inventory",
                None,
            )
        ),
        "Actual inventory provider exists",
    )

    # Invoke the actual candidate operation directly.
    # Only external inventory acquisition is simulated.

    with ExitStack() as stack:

        stack.enter_context(
            patch.object(
                deletion,
                "request_inventory",
                request_inventory,
            )
        )

        if hasattr(deletion, "pending"):

            stack.enter_context(
                patch.object(
                    deletion,
                    "pending",
                    pending,
                )
            )

        result = invoke(
            operation,
            **kwargs,
        )

    check(
        len(observed) == 1,
        "Actual caller requested inventory exactly once",
    )

    created = observed[0]

    persisted = deletion.get_intent(
        db,
        result["intent_id"],
    )

    check(
        persisted["inventory_request_id"]
        == request_id,
        "Actual queue persisted inventory identity",
    )

    check(
        persisted["created_at"] == created,
        "Actual queue timestamp preserved",
    )

    check(
        persisted["state"] == "waiting_inventory",
        "Actual queue persisted waiting state",
    )

    # Simulate the subsequent verified inventory response.
    # Keep timestamps within the real promotion contract.

    # WCCR D9A FIX2:
    # The production promotion contract requires:
    # created_at < captured_at <= accepted_at <= now.

    import time as fixture_time

    deadline = fixture_time.monotonic() + 5.0

    while int(fixture_time.time()) <= created:

        check(
            fixture_time.monotonic() < deadline,
            "Inventory clock advances within timeout",
        )

        fixture_time.sleep(0.05)

    captured = int(fixture_time.time())
    completed = captured

    check(
        created < captured <= completed
        <= int(fixture_time.time()),
        "Strict post-confirmation inventory chronology",
    )

    check(
        completed < persisted["expires_at"],
        "Inventory completion inside intent TTL",
    )

    check(
        int(fixture_time.time()) - captured <= 30,
        "Inventory snapshot freshness",
    )

    columns = [
        row[1]
        for row in db.execute(
            "PRAGMA table_info("
            "wccr_terminal_inventory_request_v1)"
        )
    ]

    check(
        "completed_at" in columns
        and "snapshot_request_id" in columns
        and "request_id" in columns,
        "Exact inventory completion schema",
    )

    updated = db.execute(
        """
        UPDATE wccr_terminal_inventory_request_v1
        SET completed_at=?,
            snapshot_request_id=?
        WHERE request_id=?
        """,
        (
            completed,
            snapshot_id,
            request_id,
        ),
    )

    check(
        updated.rowcount == 1,
        "Inventory request completed exactly once",
    )

    db.execute(
        """
        INSERT INTO wccr_terminal_scanner_inventory_v1
        VALUES (?,?,?,?)
        """,
        (
            1,
            snapshot_id,
            captured,
            completed,
        ),
    )

    check(
        db.in_transaction,
        "Caller did not commit outer transaction",
    )

    return result, snapshot_id



def assert_scope(result, operation):

    record = scope.load_scope(
        db,
        result["intent_id"],
    )

    check(
        record is not None,
        "Durable native scope exists",
    )

    expected = {
        "operation": operation,
        "actor_id": 101,
        "terminal_id": 1,
        "user_id": 201,
        "finger_slot": 1,
        "binding_id": 301,
        "target_id": 10,
    }

    check(
        all(
            record.get(key) == value
            for key, value in expected.items()
        ),
        "Exact durable scope identity",
    )

    check(
        result["state"] == "waiting_inventory",
        "Caller waits for verified inventory",
    )

    check(
        db.in_transaction,
        "Outer transaction preserved",
    )


def snapshot():

    tables = [
        row[0]
        for row in db.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name"
        )
    ]

    return {
        name: db.execute(
            'SELECT * FROM "' + name + '"'
        ).fetchall()
        for name in tables
    }


def denied(operation, label, **kwargs):

    before = snapshot()

    try:

        invoke(operation, **kwargs)

    except PermissionError:

        check(
            snapshot() == before,
            "Denied without database changes: " + label,
        )

    else:

        raise AssertionError(
            "Unauthorized operation accepted: " + label
        )


# ============================================================
# CORE 1: DELEGATED DELETE
# ============================================================

print("\nCORE 1: DELEGATED DELETE")

db.execute("BEGIN")

check(
    db.execute(
        'SELECT lower(role) FROM "user" WHERE id=101'
    ).fetchone()[0] != "superadmin",
    "Actor is not Superadmin",
)

result, snapshot_id = through_fixture("delete")

assert_scope(result, "delete")

approval_result = promote(snapshot_id)

approval_id = approval_result["approval_id"]

router.dispatch(
    db,
    approval_id=approval_id,
    context=signed_context(
        approval_id,
        "MAINTENANCE_DISPATCH",
    ),
    physical_inventory=(10,11,12,99),
    authorize=deny_technical,
)

complete(approval_id)

assert_completed(approval_id)
assert_no_enrollment()

rollback_case()


# ============================================================
# CORE 2: DELEGATED RE-REGISTER
# ============================================================

print("\nCORE 2: DELEGATED RE-REGISTER")

db.execute("BEGIN")

result, snapshot_id = through_fixture("reregister")

assert_scope(result, "reregister")

check(
    result["operation"] == "reregister",
    "Replacement response operation",
)

approval_result = promote(snapshot_id)

approval_id = approval_result["approval_id"]

router.dispatch(
    db,
    approval_id=approval_id,
    context=signed_context(
        approval_id,
        "MAINTENANCE_DISPATCH",
    ),
    physical_inventory=(10,11,12,99),
    authorize=deny_technical,
)

complete(approval_id)

assert_completed(approval_id)

assert_replacement(
    result["intent_id"],
    approval_id,
)

rollback_case()


# ============================================================
# CORE 3: INDIVIDUAL PERMISSION DENIAL
# ============================================================

print("\nCORE 3: INDIVIDUAL PERMISSIONS")

for operation, permissions in (
    ("delete", ("terminal_admin_access", "revoke")),
    (
        "reregister",
        (
            "terminal_admin_access",
            "revoke",
            "enroll",
            "replace",
        ),
    ),
):

    for permission in permissions:

        db.execute("BEGIN")

        grant(permission, "DENY")

        denied(
            operation,
            operation + ": " + permission,
        )

        rollback_case()


# ============================================================
# CORE 4: INVALID SESSION AND TARGET
# ============================================================

print("\nCORE 4: SESSION AND TARGET")

db.execute("BEGIN")

for operation in ("delete", "reregister"):

    denied(
        operation,
        "Invalid session token",
        token="wrong-token",
    )

    denied(
        operation,
        "Different terminal",
        context={"terminal_id": 2},
    )

    denied(
        operation,
        "Invalid finger slot",
        slot=3,
    )

    denied(
        operation,
        "Boolean finger slot",
        slot=True,
    )

    denied(
        operation,
        "Unknown employee",
        user_id=999999,
    )

    denied(
        operation,
        "Inactive actor",
        active=lambda uid: (
            uid != 101 and active_account(uid)
        ),
    )

    denied(
        operation,
        "Inactive employee",
        active=lambda uid: (
            uid != 201 and active_account(uid)
        ),
    )

rollback_case()


# ============================================================
# CORE 5: ATOMIC CALLER ROLLBACK
# ============================================================

print("\nCORE 5: CALLER ATOMICITY")

for operation in ("delete", "reregister"):

    db.execute("BEGIN")

    before = snapshot()

    real_queue = operations.queue_native_delete

    def invalid_response(connection, **kwargs):

        result = real_queue(connection, **kwargs)

        check(
            scope.load_scope(
                connection,
                result["intent_id"],
            ) is not None,
            "Actual scope inserted before injected failure",
        )

        return dict(result, binding_id=999999)

    with patch.object(
        operations,
        "queue_native_delete",
        invalid_response,
    ):

        try:

            through_fixture(operation)

        except PermissionError:

            check(
                snapshot() == before,
                "Caller rollback removed intent, scope and inventory request",
            )

        else:

            raise AssertionError(
                "Invalid queue response accepted"
            )

    rollback_case()


# ============================================================
# CORE 6: DUPLICATE REQUEST PROTECTION
# ============================================================

print("\nCORE 6: DUPLICATE PROTECTION")

db.execute("BEGIN")

result, snapshot_id = through_fixture("delete")

assert_scope(result, "delete")

before = snapshot()

try:

    invoke("reregister")

except (PermissionError, ValueError):

    check(
        snapshot() == before,
        "Second operation rejected without changes",
    )

else:

    raise AssertionError(
        "Concurrent native operation accepted"
    )

rollback_case()


# ============================================================
# CORE 7: COMMIT AND PERSISTENCE
# ============================================================

print("\nCORE 7: COMMIT")

db.execute("BEGIN")

result, snapshot_id = through_fixture("reregister")

assert_scope(result, "reregister")

db.commit()

db.execute("BEGIN")

assert_scope(result, "reregister")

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
print("ACTUAL NATIVE CALLER: PASS")
print("ACTUAL ERP PERMISSIONS: PASS")
print("DELEGATED DELETE: PASS")
print("DELEGATED REREGISTER: PASS")
print("DURABLE NATIVE SCOPE: PASS")
print("CALLER ROLLBACK: PASS")
print("DUPLICATE PROTECTION: PASS")
print("SESSION BOUNDARY: CONTROLLED FIXTURE")
print("D9A CORE RUNTIME TESTS: PASS")
print("=" * 76)