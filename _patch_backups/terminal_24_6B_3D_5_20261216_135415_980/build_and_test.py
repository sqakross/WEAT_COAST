import ast
import sys
import time
import uuid
import sqlite3
import importlib.util
import subprocess

from pathlib import Path
from unittest.mock import patch

root = Path(sys.argv[1])
original = Path(sys.argv[2])
candidate = Path(sys.argv[3])
previous_test = Path(sys.argv[4])

sys.path.insert(0, str(root))


def check(condition, label):

    if not condition:
        raise AssertionError(label)

    print("PASS:", label, flush=True)


def replace_once(source, old, new):

    check(
        source.count(old) == 1,
        "Unique source anchor: " + old.strip()[:65],
    )

    return source.replace(old, new, 1)


source = original.read_text(encoding="utf-8-sig")

check(
    "WCCR_NATIVE_DELETE_QUEUE_V1" not in source,
    "Patch not previously installed",
)

# Keep the public ERP queue signature unchanged.
# Both entry points share the same original queue implementation.

old_header = """def queue_delete(
    db, *,
    actor_id,
    terminal_id,
    user_id,
    finger_slot,
    target_id,
    binding_id,
    reason
):"""

new_header = """def _queue_delete(
    db, *,
    actor_id,
    terminal_id,
    user_id,
    finger_slot,
    target_id,
    binding_id,
    reason,
    native_operation=None,
    account_active=None
):"""

source = replace_once(
    source,
    old_header,
    new_header,
)

old_authorization = """    require_authorized(db, actor_id, terminal_id)

    now = int(time.time())"""

new_authorization = """    # WCCR_NATIVE_DELETE_QUEUE_V1

    if native_operation is None:

        require_authorized(db, actor_id, terminal_id)

    else:

        from services.terminal_employee_maintenance_authorization_v1 import (
            authorization as employee_authorization,
        )

        require(
            type(native_operation) is str
            and native_operation in ("delete", "reregister"),
            "Invalid native employee operation"
        )

        require(
            callable(account_active),
            "Account activity provider required"
        )

        authorize = employee_authorization(
            db,
            authenticated_actor_id=actor_id,
            terminal_id=terminal_id,
            user_id=user_id,
            account_active=account_active,
            replacement=native_operation == "reregister",
        )

        if authorize(
            actor_id, terminal_id, "delete_one"
        ) is not True:

            raise PermissionError(
                "Native employee deletion denied"
            )

    now = int(time.time())"""

source = replace_once(
    source,
    old_authorization,
    new_authorization,
)

old_result = """        result = get_intent(db, intent_id)

    except BaseException:"""

new_result = """        result = get_intent(db, intent_id)

        if native_operation is not None:

            from services.terminal_employee_delete_scope_v1 import (
                bind_intent,
            )

            require(
                result is not None
                and result["state"] == "waiting_inventory"
                and result["created_at"]
                    <= int(time.time()) < result["expires_at"],
                "Native delete intent expired"
            )

            scope = bind_intent(
                db,
                intent_id=intent_id,
                authenticated_actor_id=actor_id,
                terminal_id=terminal_id,
                user_id=user_id,
                finger_slot=finger_slot,
                binding_id=binding_id,
                target_id=target_id,
                operation=native_operation,
                account_active=account_active,
            )

            require(
                scope["intent_id"] == intent_id
                and scope["operation"] == native_operation,
                "Native employee scope mismatch"
            )

    except BaseException:"""

source = replace_once(
    source,
    old_result,
    new_result,
)

wrappers = '''

def queue_delete(
    db, *,
    actor_id,
    terminal_id,
    user_id,
    finger_slot,
    target_id,
    binding_id,
    reason
):
    """Original ERP employee deletion entry point."""

    return _queue_delete(
        db,
        actor_id=actor_id,
        terminal_id=terminal_id,
        user_id=user_id,
        finger_slot=finger_slot,
        target_id=target_id,
        binding_id=binding_id,
        reason=reason,
    )


def queue_native_delete(
    db, *,
    actor_id,
    terminal_id,
    user_id,
    finger_slot,
    target_id,
    binding_id,
    operation,
    account_active
):
    """Trusted native admin entry point.

    Caller must derive actor_id from authenticated admin session.
    Never expose this function directly to an untrusted request.
    """

    require(
        type(operation) is str
        and operation in ("delete", "reregister"),
        "Invalid native employee operation"
    )

    reason = (
        "Fingerprint replacement requested from terminal administration"
        if operation == "reregister"
        else "Employee fingerprint deletion requested from terminal administration"
    )

    return _queue_delete(
        db,
        actor_id=actor_id,
        terminal_id=terminal_id,
        user_id=user_id,
        finger_slot=finger_slot,
        target_id=target_id,
        binding_id=binding_id,
        reason=reason,
        native_operation=operation,
        account_active=account_active,
    )

'''

source = replace_once(
    source,
    "\ndef promote_verified_inventory(",
    wrappers + "\ndef promote_verified_inventory(",
)

ast.parse(source)

candidate.write_text(source, encoding="utf-8")

check(True, "Complete candidate syntax")

# Verify that unrelated functions, including inventory promotion,
# have not changed.

before_tree = ast.parse(
    original.read_text(encoding="utf-8-sig")
)

after_tree = ast.parse(source)

before_functions = {
    node.name: ast.dump(node)
    for node in before_tree.body
    if isinstance(node, ast.FunctionDef)
}

after_functions = {
    node.name: ast.dump(node)
    for node in after_tree.body
    if isinstance(node, ast.FunctionDef)
}

for name, body in before_functions.items():

    if name == "queue_delete":
        continue

    check(
        after_functions.get(name) == body,
        "Original function preserved: " + name,
    )

# Verify original ERP API signature.

before_queue = next(
    node for node in before_tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "queue_delete"
)

after_queue = next(
    node for node in after_tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "queue_delete"
)

check(
    ast.dump(before_queue.args)
    == ast.dump(after_queue.args),
    "Original ERP queue signature preserved",
)

# Load candidate under its actual module name so the scope
# service imports the candidate, not the production version.

module_name = "services.terminal_employee_delete_intent_v1"

spec = importlib.util.spec_from_file_location(
    module_name,
    candidate,
)

deletion = importlib.util.module_from_spec(spec)

sys.modules[module_name] = deletion

spec.loader.exec_module(deletion)

from services import terminal_employee_delete_scope_v1 as scope

from services.terminal_permission_registry_v1 import (
    required_permissions,
)

check(
    scope.get_intent is deletion.get_intent,
    "Scope uses actual candidate intent reader",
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
    request_id TEXT PRIMARY KEY,
    actor_id INTEGER NOT NULL,
    terminal_id INTEGER NOT NULL,
    created_at INTEGER NOT NULL
);

CREATE TABLE wccr_terminal_maintenance_approval_v1 (
    terminal_id INTEGER NOT NULL,
    state TEXT NOT NULL
);

CREATE TABLE wccr_terminal_enrollment_intent_v1 (
    terminal_id INTEGER NOT NULL,
    state TEXT NOT NULL
);
""")

db.execute("BEGIN")

deletion.install_schema(db)
scope.install_schema(db)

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

    permissions = required_permissions(action)

    check(bool(permissions), "Permission: " + action)

    for code in permissions:

        db.execute(
            """
            INSERT OR REPLACE INTO erp_access_override
            VALUES (101,?,?)
            """,
            (code,effect),
        )


grant("terminal_admin_access")
grant("revoke")

db.commit()


# Controlled inventory provider.
# Its writes use the same transaction as the actual queue.

def request_inventory(
    connection, *, terminal_id, actor_id, now
):

    request_id = str(uuid.uuid4())

    connection.execute(
        """
        INSERT INTO wccr_terminal_inventory_request_v1
        VALUES (?,?,?,?)
        """,
        (request_id,actor_id,terminal_id,now),
    )

    return {
        "request_id": request_id,
        "actor_id": actor_id,
        "created_at": now,
    }


def pending(connection, *, terminal_id, now):
    return None


def counts():

    return tuple(
        db.execute(
            "SELECT COUNT(*) FROM " + table
        ).fetchone()[0]
        for table in (
            deletion.TABLE,
            scope.TABLE,
            "wccr_terminal_inventory_request_v1",
        )
    )


def native(**changes):

    args = {
        "actor_id": 101,
        "terminal_id": 1,
        "user_id": 201,
        "finger_slot": 1,
        "target_id": 10,
        "binding_id": 301,
        "operation": "delete",
        "account_active": account_active,
    }

    args.update(changes)

    return deletion.queue_native_delete(db, **args)


def legacy(**changes):

    args = {
        "actor_id": 101,
        "terminal_id": 1,
        "user_id": 201,
        "finger_slot": 1,
        "target_id": 10,
        "binding_id": 301,
        "reason": "Legacy ERP employee deletion",
    }

    args.update(changes)

    return deletion.queue_delete(db, **args)


def rejected(operation, label):

    before = counts()

    try:

        operation()

    except (PermissionError, ValueError, sqlite3.IntegrityError):

        check(
            counts() == before,
            label + " - no partial writes",
        )

        return

    raise AssertionError(label)


def expire(intent_id):

    db.execute(
        f"""
        UPDATE {deletion.TABLE}
        SET state='expired',
            finished_at=?,
            error_code='TEST_EXPIRED'
        WHERE intent_id=?
        """,
        (int(time.time()),intent_id),
    )


with patch.object(
    deletion,
    "request_inventory",
    request_inventory,
), patch.object(
    deletion,
    "pending",
    pending,
):

    db.execute("BEGIN")

    rejected(
        legacy,
        "Delegated actor cannot use legacy technical authorization",
    )

    rejected(
        lambda: native(actor_id=102),
        "Unauthorized actor denied",
    )

    rejected(
        lambda: native(operation="clear_all"),
        "Clear all denied",
    )

    rejected(
        lambda: native(operation=None),
        "Missing operation cannot fall back to legacy",
    )

    rejected(
        lambda: native(operation="reregister"),
        "Replacement without permissions denied",
    )

    rejected(
        lambda: native(user_id=202),
        "Foreign employee binding denied",
    )

    rejected(
        lambda: native(binding_id=302),
        "Wrong binding denied",
    )

    rejected(
        lambda: native(target_id=11),
        "Wrong fingerprint target denied",
    )

    result = native()

    intent_id = result["intent_id"]

    saved = scope.load_scope(db,intent_id)

    check(
        counts() == (1,1,1),
        "Intent, scope and inventory created atomically",
    )

    check(
        saved["actor_id"] == 101
        and saved["user_id"] == 201
        and saved["finger_slot"] == 1
        and saved["binding_id"] == 301
        and saved["target_id"] == 10
        and saved["operation"] == "delete",
        "Exact native fingerprint scope persisted",
    )

    rejected(
        native,
        "Duplicate native queue denied",
    )

    db.rollback()

    db.execute("BEGIN")

    check(
        counts() == (0,0,0),
        "Caller rollback removes all three records",
    )

    # Inject a failure after the actual intent and inventory
    # have been inserted.

    def fail_scope(connection, **kwargs):

        check(
            counts() == (1,0,1),
            "Failure injected after intent and inventory creation",
        )

        raise PermissionError("Injected scope failure")

    with patch.object(scope,"bind_intent",fail_scope):

        rejected(
            native,
            "Scope failure rolls back entire queue",
        )

    check(
        counts() == (0,0,0),
        "No orphan inventory request after scope failure",
    )

    # Inject failure after scope itself has been persisted.

    real_bind = scope.bind_intent

    def fail_after_bind(connection, **kwargs):

        real_bind(connection, **kwargs)

        check(
            counts() == (1,1,1),
            "Failure injected after scope persistence",
        )

        raise PermissionError("Injected post-scope failure")

    with patch.object(scope,"bind_intent",fail_after_bind):

        rejected(
            native,
            "Post-scope failure rolls back all records",
        )

    grant("enroll")
    grant("replace")

    replacement = native(operation="reregister")

    replacement_id = replacement["intent_id"]

    check(
        scope.load_scope(
            db,replacement_id
        )["operation"] == "reregister",
        "Replacement operation stored explicitly",
    )

    authorize = scope.authorize_intent(
        db,
        intent_id=replacement_id,
        account_active=account_active,
    )

    check(
        authorize(101,1,"delete_one"),
        "Persisted replacement authorization valid",
    )

    grant("replace","DENY")

    check(
        not authorize(101,1,"delete_one"),
        "Replacement permission revocation enforced",
    )

    grant("replace")

    expire(replacement_id)

    # Preserve the original ERP path.
    # Only its authorization callback is controlled here.

    with patch.object(
        deletion,
        "authorization",
        lambda connection, actor_id: (
            lambda actor, terminal, action:
                actor == 101
                and terminal == 1
                and action == "delete_one"
        ),
    ):

        old = legacy()

        check(
            old["state"] == "waiting_inventory",
            "Original ERP queue remains functional",
        )

        check(
            scope.load_scope(
                db,old["intent_id"]
            ) is None,
            "Legacy ERP queue does not create native scope",
        )

        expire(old["intent_id"])

        reason_only = legacy(
            reason="Fingerprint replacement requested from terminal administration"
        )

        check(
            scope.load_scope(
                db,reason_only["intent_id"]
            ) is None,
            "Legacy replacement reason grants no native scope",
        )

        expire(reason_only["intent_id"])

    check(
        db.in_transaction,
        "Caller transaction preserved",
    )

    db.commit()

    db.execute("BEGIN")

    check(
        scope.load_scope(
            db,replacement_id
        )["operation"] == "reregister",
        "Committed native scope remains durable",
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

# Run the previous scope regression independently against
# the unchanged installed scope service.

result = subprocess.run(
    [
        sys.executable,
        "-B",
        "-u",
        str(previous_test),
        str(root),
        str(
            root / "services"
            / "terminal_employee_delete_scope_v1.py"
        ),
    ],
    cwd=str(root),
    capture_output=True,
    text=True,
)

print(result.stdout)

if result.stderr:
    print(result.stderr)

check(
    result.returncode == 0,
    "Previous scope regression process",
)

check(
    "EMPLOYEE DELETE SCOPE CORE TESTS: PASS"
    in result.stdout,
    "Previous scope regression preserved",
)

print("=" * 76)
print("DELETE QUEUE IMPLEMENTATION: ACTUAL CANDIDATE")
print("EMPLOYEE AUTHORIZATION: ACTUAL")
print("SCOPE PERSISTENCE: ACTUAL")
print("INVENTORY PROVIDER: CONTROLLED FIXTURE")
print("ACCOUNT ACTIVITY: CONTROLLED FIXTURE")
print("LEGACY SUCCESS AUTHORIZATION: CONTROLLED FIXTURE")
print("DATABASE: ISOLATED MEMORY ONLY")
print("ATOMIC NATIVE DELETE QUEUE CORE TESTS: PASS")
print("=" * 76)