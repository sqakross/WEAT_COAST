import hashlib
import pathlib
import sqlite3
import sys
import time

root = pathlib.Path(sys.argv[1])
backup = pathlib.Path(sys.argv[2])

policy = root / "services" / "terminal_employee_delete_policy_v1.py"
target = root / "services" / "terminal_employee_delete_approval_v1.py"

expected = (
    "02790F29378DAE0BFD2E0D7F2B3FAD829"
    "DF41E6C3F44CC3378EFC5EE7006EAD3"
)

installed = False

def require(condition, message):
    if not condition:
        raise RuntimeError(message)
    print("PASS:", message)

def sha(data):
    return hashlib.sha256(data).hexdigest().upper()

try:
    print("WCCR TERMINAL - STEP 17.3A.2")
    print("MODE: EMPLOYEE DELETE APPROVAL PREPARATION")
    print("DATABASE MODIFIED: NO")
    print("LIVE DISPATCH ENABLED: NO")
    print("=" * 80)

    require(
        sha(policy.read_bytes()) == expected,
        "STEP 17.3A.1 checkpoint verified"
    )

    require(
        not target.exists(),
        "New approval module target absent"
    )

    protected = {}

    for name in (
        "terminal_employee_delete_policy_v1.py",
        "terminal_maintenance_policy_v1.py",
        "terminal_maintenance_approval_v1.py",
        "terminal_maintenance_recovery_v1.py",
        "terminal_scanner_management_v1.py",
        "terminal_scanner_inventory_runtime_v1.py",
        "terminal_maintenance_admin_v1.py",
    ):
        path = root / "services" / name
        protected[path] = sha(path.read_bytes())

    source = '''"""Employee-scoped deletion approval preparation.

This module does not enqueue, dispatch or execute scanner
operations. The returned plan must be consumed by a trusted
transactional integration that revalidates all identities.
"""

import secrets
import time

from services.terminal_employee_delete_policy_v1 import (
    plan_employee_delete,
)

from services.terminal_maintenance_policy_v1 import (
    require,
    identity,
    fingerprint_id,
)

from services.terminal_maintenance_approval_v1 import (
    TABLE,
    TTL_SECONDS,
    transaction,
    token,
    authorize_actor,
)

from services.terminal_maintenance_admin_v1 import (
    authorization,
)

from services.terminal_scanner_inventory_runtime_v1 import (
    require_fresh_snapshot,
)


def prepare_employee_delete(
    db,
    *,
    actor_id,
    terminal_id,
    user_id,
    finger_slot,
    target_id,
    snapshot_request_id,
    reason,
):
    transaction(db)

    identity(actor_id)
    identity(terminal_id)
    identity(user_id)
    fingerprint_id(target_id)

    require(
        db.execute(
            "PRAGMA recursive_triggers"
        ).fetchone()[0] == 1,
        "Recursive triggers required"
    )

    require(
        type(reason) is str
        and 3 <= len(reason.strip()) <= 256,
        "Administrative reason required"
    )

    token(snapshot_request_id)

    authorize = authorization(db, actor_id)

    authorize_actor(
        authorize,
        actor_id,
        terminal_id,
        "delete_one"
    )

    now = int(time.time())

    snapshot = require_fresh_snapshot(
        db,
        terminal_id=terminal_id,
        now=now,
    )

    require(
        snapshot["request_id"] == snapshot_request_id,
        "Scanner inventory changed; refresh required"
    )

    token(snapshot["scanner_uid"])
    token(snapshot["key_id"])

    require(
        db.execute(
            f"""
            SELECT 1 FROM {TABLE}
            WHERE terminal_id=?
              AND state IN (
                  'approved',
                  'dispatched',
                  'recovery_required'
              )
            LIMIT 1
            """,
            (terminal_id,)
        ).fetchone() is None,
        "Another maintenance operation is unresolved"
    )

    plan = plan_employee_delete(
        db,
        terminal_id=terminal_id,
        user_id=user_id,
        finger_slot=finger_slot,
        target_id=target_id,
        physical_inventory=snapshot["physical_inventory"],
    )

    rows = db.execute(
        """
        SELECT id, verified_at
        FROM wccr_terminal_fingerprint_v1
        WHERE terminal_id=?
          AND user_id=?
          AND finger_slot=?
          AND fingerprint_id=?
          AND state='active'
        """,
        (
            terminal_id,
            user_id,
            finger_slot,
            target_id,
        )
    ).fetchall()

    require(
        len(rows) == 1,
        "Unique active binding required"
    )

    binding_id, verified_at = rows[0]

    identity(binding_id)

    require(
        verified_at is not None,
        "Verified binding required"
    )

    return {
        "approval_id": secrets.token_hex(32),
        "operation": "employee_delete",
        "state": "prepared",
        "actor_id": actor_id,
        "terminal_id": terminal_id,
        "user_id": user_id,
        "binding_id": binding_id,
        "binding_verified_at": verified_at,
        "finger_slot": finger_slot,
        "target_id": target_id,
        "scanner_uid": snapshot["scanner_uid"],
        "key_id": snapshot["key_id"],
        "snapshot_request_id": snapshot_request_id,
        "action": "delete_one",
        "before": plan["before"],
        "expected_after": plan["expected_after"],
        "reason": reason.strip(),
        "created_at": now,
        "expires_at": now + TTL_SECONDS,
    }
'''

    compile(source, str(target), "exec")

    sys.path.insert(0, str(root))

    namespace = {}

    exec(
        compile(source, str(target), "exec"),
        namespace
    )

    prepare = namespace["prepare_employee_delete"]

    # Isolated SQLite tests.
    # No production database connection.

    db = sqlite3.connect(":memory:")

    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA recursive_triggers=ON")

    db.executescript("""
        CREATE TABLE wccr_terminal_fingerprint_v1 (
            id INTEGER PRIMARY KEY,
            terminal_id INTEGER,
            user_id INTEGER,
            finger_slot INTEGER,
            fingerprint_id INTEGER,
            state TEXT,
            verified_at TEXT
        );

        CREATE TABLE wccr_terminal_enrollment_intent_v1 (
            terminal_id INTEGER,
            state TEXT
        );

        CREATE TABLE wccr_terminal_maintenance_approval_v1 (
            terminal_id INTEGER,
            state TEXT
        );
    """)

    db.execute("BEGIN")

    db.executemany(
        """
        INSERT INTO wccr_terminal_fingerprint_v1
        VALUES (?,?,?,?,?,?,?)
        """,
        [
            (101,1,6,1,8,"active","verified"),
            (102,1,6,2,9,"active","verified"),
            (103,1,7,1,10,"active","verified"),
        ]
    )

    snapshot = {
        "request_id": "snapshot-test-001",
        "scanner_uid": "scanner-test",
        "key_id": "key-test",
        "physical_inventory": [8,9,10,11],
    }

    # Replace only external authorization and signed
    # snapshot retrieval in the isolated test namespace.
    # Production module retains real implementations.

    permission = {"allowed": True}
    snapshot_status = {"fresh": True}

    def test_authorization(connection, actor):
        return lambda a, t, action: (
            permission["allowed"]
            and a == 1
            and t == 1
            and action == "delete_one"
        )

    def test_snapshot(connection, *, terminal_id, now):

        if not snapshot_status["fresh"]:
            raise ValueError("Stale snapshot")

        if terminal_id != 1:
            raise ValueError("Wrong terminal")

        return dict(snapshot)

    namespace["authorization"] = test_authorization
    namespace["require_fresh_snapshot"] = test_snapshot

    def execute(**changes):

        args = {
            "actor_id": 1,
            "terminal_id": 1,
            "user_id": 6,
            "finger_slot": 1,
            "target_id": 8,
            "snapshot_request_id": "snapshot-test-001",
            "reason": "Employee requested fingerprint removal",
        }

        args.update(changes)

        return prepare(db, **args)

    def rejected(label, **changes):

        try:
            execute(**changes)

        except (ValueError, PermissionError):
            print("PASS:", label)

        else:
            raise RuntimeError(
                "Unexpected acceptance: " + label
            )

    before_rows = db.execute(
        "SELECT * FROM wccr_terminal_fingerprint_v1"
    ).fetchall()

    changes_before = db.total_changes

    result = execute()

    require(
        result["state"] == "prepared",
        "Approval prepared but not dispatched"
    )

    require(
        result["binding_id"] == 101
        and result["user_id"] == 6
        and result["finger_slot"] == 1
        and result["target_id"] == 8,
        "Exact employee binding identity retained"
    )

    require(
        result["expected_after"] == (9,10,11),
        "Only selected fingerprint scheduled for removal"
    )

    require(
        result["scanner_uid"] == snapshot["scanner_uid"]
        and result["key_id"] == snapshot["key_id"],
        "Authenticated scanner identity retained"
    )

    require(
        result["expires_at"] - result["created_at"]
        == namespace["TTL_SECONDS"],
        "Existing maintenance expiration policy preserved"
    )

    require(
        len(result["approval_id"]) == 64
        and result["approval_id"] != execute()["approval_id"],
        "Unique approval identities generated"
    )

    rejected(
        "Other employee rejected",
        user_id=7
    )

    rejected(
        "Wrong fingerprint slot rejected",
        finger_slot=2
    )

    rejected(
        "Other employee fingerprint rejected",
        target_id=10
    )

    rejected(
        "Wrong administrator rejected",
        actor_id=2
    )

    rejected(
        "Wrong terminal rejected",
        terminal_id=2
    )

    rejected(
        "Missing reason rejected",
        reason=""
    )

    rejected(
        "Changed snapshot identity rejected",
        snapshot_request_id="old-snapshot"
    )

    permission["allowed"] = False

    rejected("Administrative permission denied")

    permission["allowed"] = True

    snapshot_status["fresh"] = False

    rejected("Stale physical inventory rejected")

    snapshot_status["fresh"] = True

    require(
        db.total_changes == changes_before,
        "Approval preparation performs no database writes"
    )

    db.execute("""
        INSERT INTO wccr_terminal_maintenance_approval_v1
        VALUES (1,'approved')
    """)

    rejected("Parallel maintenance approval rejected")

    db.execute("""
        UPDATE wccr_terminal_maintenance_approval_v1
        SET state='dispatched'
    """)

    rejected("Dispatched maintenance blocks approval")

    db.execute("""
        UPDATE wccr_terminal_maintenance_approval_v1
        SET state='recovery_required'
    """)

    rejected("Unresolved maintenance recovery blocks approval")

    db.execute("""
        DELETE FROM wccr_terminal_maintenance_approval_v1
    """)

    db.execute("""
        INSERT INTO wccr_terminal_enrollment_intent_v1
        VALUES (1,'queued')
    """)

    rejected("Parallel enrollment rejected")

    db.execute("""
        DELETE FROM wccr_terminal_enrollment_intent_v1
    """)

    require(
        db.execute(
            "SELECT * FROM wccr_terminal_fingerprint_v1"
        ).fetchall() == before_rows,
        "All active employee bindings unchanged"
    )

    require(
        db.execute(
            "SELECT COUNT(*) FROM "
            "wccr_terminal_maintenance_approval_v1"
        ).fetchone()[0] == 0,
        "No scanner operation queued"
    )

    db.rollback()
    db.close()

    for path, digest in protected.items():

        require(
            sha(path.read_bytes()) == digest,
            "Protected source unchanged: " + path.name
        )

    staged = backup / target.name

    staged.write_bytes(source.encode("utf-8"))

    compile(staged.read_bytes(), str(staged), "exec")

    require(
        not target.exists(),
        "Final installation guard"
    )

    with target.open("xb") as output:

        installed = True
        output.write(staged.read_bytes())

    require(
        target.read_bytes() == staged.read_bytes(),
        "Installed approval module verified"
    )

    for path, digest in protected.items():

        require(
            sha(path.read_bytes()) == digest,
            "Final protected checkpoint: " + path.name
        )

    print()
    print("SHA256:", sha(target.read_bytes()))
    print("EMPLOYEE APPROVAL PREPARATION: INSTALLED")
    print("ACTIVE BINDINGS: UNCHANGED")
    print("PROTECTED SERVICES:", len(protected))
    print("PRODUCTION APPROVAL QUEUE: UNCHANGED")
    print("DATABASE MODIFIED: NO")
    print("LIVE DISPATCH ENABLED: NO")
    print("ERP RESTART: NOT REQUIRED")
    print("RESULT: PASS")

except Exception as exc:

    print("FAIL:", repr(exc))

    if installed and target.exists():

        target.unlink()

        print("ROLLBACK: VERIFIED")

    print("RESULT: FAIL")
    sys.exit(1)
