import sys
import sqlite3
import hashlib
from pathlib import Path

root = Path(sys.argv[1])
backup = Path(sys.argv[2])

sys.path.insert(0, str(root))
sys.dont_write_bytecode = True

target = root / "services/terminal_employee_delete_dispatch_v1.py"

protected = {
    "services/terminal_employee_delete_policy_v1.py":
        "02790F29378DAE0BFD2E0D7F2B3FAD829DF41E6C3F44CC3378EFC5EE7006EAD3",
    "services/terminal_employee_delete_approval_v1.py":
        "20EB03CA36573CBDC73B4AC6F5F31BE68D74E90271CA3B217DCF3AC1F0075E1D",
    "services/terminal_employee_delete_storage_v1.py":
        "7FAFDF722865E43668A83190DB1C9D84FF718C08DB0382D4C6FD4A666DA2E2CE",
    "services/terminal_employee_delete_persistence_v1.py":
        "B385E432434307F628EFCBDF3E569F2830C7E7C1D61C44B437F16C8B43AC9E9A",
    "services/terminal_maintenance_approval_v1.py":
        "B80449CFBFD50250096DC085BDDDCBE5A2863BFB9E1F68645BCFB47BA08E459F",
    "services/terminal_maintenance_policy_v1.py":
        "8AA1C68FFCFEB50EFD8C831676B455B0C27830FBE4CE682338E3068D4A5EE163",
    "services/terminal_maintenance_recovery_v1.py":
        "3F7CD4845158585CCE14019DC2F0A4A4CD71B4D896609D3045BBE6A6FDA4AE06",
}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()

def check(condition, message):
    if not condition:
        raise RuntimeError(message)
    print("PASS:", message)

source = '''"""Employee fingerprint deletion dispatch V1.

Staged service. Requires verified signed terminal context.
No HTTP registration or direct scanner communication.
"""

from services.terminal_employee_delete_storage_v1 import (
    TABLE as EMPLOYEE_TABLE,
)

from services.terminal_employee_delete_policy_v1 import (
    plan_employee_delete,
)

from services.terminal_maintenance_policy_v1 import (
    require,
    verify_before,
)

from services.terminal_maintenance_approval_v1 import (
    TABLE as APPROVAL_TABLE,
    transaction,
    load,
    match_context,
    authorize_actor,
    decode,
)


def load_employee_identity(db, approval_id):
    transaction(db)

    cursor = db.execute(
        f"""
        SELECT *
        FROM {EMPLOYEE_TABLE}
        WHERE approval_id=?
        """,
        (approval_id,)
    )

    row = cursor.fetchone()

    require(
        row is not None,
        "Employee deletion identity missing"
    )

    return dict(zip(
        (column[0] for column in cursor.description),
        row
    ))


def require_active_binding(db, approval, employee):
    require(
        approval["approval_id"] == employee["approval_id"]
        and approval["terminal_id"] == employee["terminal_id"]
        and approval["action"] == "delete_one"
        and approval["target_id"] == employee["fingerprint_id"]
        and approval["created_at"] == employee["created_at"],
        "Employee approval identity mismatch"
    )

    rows = db.execute(
        """
        SELECT id,terminal_id,user_id,finger_slot,
               fingerprint_id,state,verified_at
        FROM wccr_terminal_fingerprint_v1
        WHERE id=?
        """,
        (employee["binding_id"],)
    ).fetchall()

    expected = (
        employee["binding_id"],
        employee["terminal_id"],
        employee["user_id"],
        employee["finger_slot"],
        employee["fingerprint_id"],
        "active",
        employee["binding_verified_at"],
    )

    require(
        len(rows) == 1
        and tuple(rows[0]) == expected,
        "Employee fingerprint binding changed"
    )


def dispatch_employee_delete(
    db, *,
    approval_id,
    context,
    physical_inventory,
    authorize,
):
    transaction(db)

    require(
        db.execute(
            "PRAGMA recursive_triggers"
        ).fetchone()[0] == 1,
        "Recursive triggers required"
    )

    approval = load(db, approval_id)

    now = match_context(
        approval,
        context,
        "MAINTENANCE_DISPATCH"
    )

    require(
        approval["state"] == "approved",
        "Approval already used"
    )

    require(
        approval["created_at"] <= now < approval["expires_at"],
        "Approval expired"
    )

    employee = load_employee_identity(
        db, approval_id
    )

    authorize_actor(
        authorize,
        approval["actor_id"],
        approval["terminal_id"],
        approval["action"],
    )

    require_active_binding(
        db, approval, employee
    )

    plan = plan_employee_delete(
        db,
        terminal_id=employee["terminal_id"],
        user_id=employee["user_id"],
        finger_slot=employee["finger_slot"],
        target_id=employee["fingerprint_id"],
        physical_inventory=physical_inventory,
    )

    verify_before(
        {"before": decode(approval["before_json"])},
        physical_inventory,
    )

    require(
        plan["expected_after"]
        == decode(approval["after_json"]),
        "Approved deletion plan changed"
    )

    result = {
        "approval_id": approval_id,
        "terminal_id": approval["terminal_id"],
        "scanner_uid": approval["scanner_uid"],
        "action": "delete_one",
        "target_id": employee["fingerprint_id"],
        "before": plan["before"],
        "expected_after": plan["expected_after"],
        "expires_at": approval["expires_at"],
    }

    updated = db.execute(
        f"""
        UPDATE {APPROVAL_TABLE}
        SET state='dispatched',
            dispatched_at=?
        WHERE approval_id=?
          AND state='approved'
        """,
        (now, approval_id)
    )

    require(
        updated.rowcount == 1,
        "Approval consumption failed"
    )

    return result
'''

installed = False

print("=" * 80)
print("WCCR TERMINAL - STEP 17.3A.3.3")
print("EMPLOYEE DELETE DISPATCH")
print("MODE: SOURCE INSTALL + ISOLATED SQLITE TEST")
print("PRODUCTION DATABASE MODIFIED: NO")
print("LIVE DISPATCH ENABLED: NO")
print("=" * 80)

try:
    check(not target.exists(), "New target absent")

    for relative, expected in protected.items():
        check(
            sha(root / relative) == expected,
            "Checkpoint: " + relative
        )

    from services.terminal_employee_delete_storage_v1 import (
        install_schema,
        TABLE as EMPLOYEE_TABLE,
    )

    from services.terminal_maintenance_approval_v1 import (
        TABLE as APPROVAL_TABLE,
        SCHEMA,
        INDEX,
        encode,
        dispatch as legacy_dispatch,
    )

    namespace = {}

    exec(
        compile(source, str(target), "exec"),
        namespace
    )

    check(True, "Candidate syntax and real imports")

    dispatch = namespace["dispatch_employee_delete"]

    db = sqlite3.connect(":memory:")

    try:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA recursive_triggers=ON")

        db.executescript("""
            CREATE TABLE "user" (
                id INTEGER PRIMARY KEY
            );

            CREATE TABLE wccr_terminals_v1 (
                id INTEGER PRIMARY KEY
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

            CREATE TABLE wccr_terminal_enrollment_intent_v1 (
                id INTEGER PRIMARY KEY,
                terminal_id INTEGER NOT NULL,
                state TEXT NOT NULL
            );

            INSERT INTO "user" VALUES (1),(10),(20);
            INSERT INTO wccr_terminals_v1 VALUES (1);

            INSERT INTO wccr_terminal_fingerprint_v1
            VALUES
                (100,1,10,1,8,'active','verified1'),
                (101,1,10,2,9,'active','verified2'),
                (102,1,20,1,10,'active','verified3');
        """)

        db.execute("BEGIN IMMEDIATE")
        db.execute(SCHEMA)
        db.execute(INDEX)

        install_schema(db)

        approval_id = "a" * 64

        db.execute(
            f"""
            INSERT INTO {APPROVAL_TABLE} (
                approval_id,terminal_id,scanner_uid,
                key_id,actor_id,action,target_id,
                before_json,after_json,reason,
                created_at,expires_at,state
            )
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,'approved')
            """,
            (
                approval_id,1,"scanner1","key1",1,
                "delete_one",8,
                encode((8,9,10)),
                encode((9,10)),
                "Employee fingerprint deletion",
                1000,1300,
            )
        )

        db.execute(
            f"""
            INSERT INTO {EMPLOYEE_TABLE} (
                approval_id,binding_id,terminal_id,
                user_id,finger_slot,fingerprint_id,
                binding_verified_at,snapshot_request_id,
                created_at
            )
            VALUES (?,?,?,?,?,?,?,?,?)
            """,
            (
                approval_id,100,1,10,1,8,
                "verified1","snapshot1",1000,
            )
        )

        db.commit()

        check(True, "Actual storage schemas initialized")

        context = {
            "terminal_id": 1,
            "scanner_uid": "scanner1",
            "key_id": "key1",
            "action": "MAINTENANCE_DISPATCH",
            "accepted_at": 1100,
        }

        def authorize(actor_id, terminal_id, action):
            return (
                actor_id == 1
                and terminal_id == 1
                and action == "delete_one"
            )

        def invoke(**overrides):
            arguments = {
                "approval_id": approval_id,
                "context": dict(context),
                "physical_inventory": (8,9,10),
                "authorize": authorize,
            }

            arguments.update(overrides)

            return dispatch(db, **arguments)

        def state():
            return db.execute(
                f"""
                SELECT state,dispatched_at
                FROM {APPROVAL_TABLE}
                WHERE approval_id=?
                """,
                (approval_id,)
            ).fetchone()

        def fingerprints():
            return db.execute("""
                SELECT *
                FROM wccr_terminal_fingerprint_v1
                ORDER BY id
            """).fetchall()

        original = fingerprints()

        def rejected(message, expected, operation):
            try:
                operation()
            except Exception as error:
                check(
                    expected.lower() in str(error).lower(),
                    message + ": " + str(error)
                )
            else:
                raise RuntimeError(
                    "Unexpected acceptance: " + message
                )

        def test_rejection(
            message,
            expected,
            mutation=None,
            **overrides
        ):
            db.execute("BEGIN IMMEDIATE")

            try:
                if mutation is not None:
                    mutation()

                rejected(
                    message,
                    expected,
                    lambda: invoke(**overrides)
                )

                check(
                    state() == ("approved", None),
                    "Approval not consumed"
                )

            finally:
                db.rollback()

            check(
                fingerprints() == original,
                "Fingerprint bindings preserved"
            )

        test_rejection(
            "Expired approval rejected",
            "Approval expired",
            context=dict(context, accepted_at=1300)
        )

        test_rejection(
            "Premature dispatch rejected",
            "Approval expired",
            context=dict(context, accepted_at=999)
        )

        test_rejection(
            "Wrong terminal rejected",
            "Terminal identity mismatch",
            context=dict(context, terminal_id=2)
        )

        test_rejection(
            "Wrong scanner rejected",
            "Terminal identity mismatch",
            context=dict(context, scanner_uid="other")
        )

        test_rejection(
            "Wrong device key rejected",
            "Terminal identity mismatch",
            context=dict(context, key_id="other")
        )

        test_rejection(
            "Wrong signed action rejected",
            "Wrong signed action",
            context=dict(
                context,
                action="MAINTENANCE_CONFIRM"
            )
        )

        test_rejection(
            "Revoked administrator permission rejected",
            "Administrative authorization denied",
            authorize=lambda *args: False
        )

        test_rejection(
            "Changed employee rejected",
            "Employee fingerprint binding changed",
            mutation=lambda: db.execute("""
                UPDATE wccr_terminal_fingerprint_v1
                SET user_id=20 WHERE id=100
            """)
        )

        test_rejection(
            "Changed slot rejected",
            "Employee fingerprint binding changed",
            mutation=lambda: db.execute("""
                UPDATE wccr_terminal_fingerprint_v1
                SET finger_slot=2 WHERE id=100
            """)
        )

        test_rejection(
            "Changed verification rejected",
            "Employee fingerprint binding changed",
            mutation=lambda: db.execute("""
                UPDATE wccr_terminal_fingerprint_v1
                SET verified_at='changed' WHERE id=100
            """)
        )

        test_rejection(
            "Revoked binding rejected",
            "Employee fingerprint binding changed",
            mutation=lambda: db.execute("""
                UPDATE wccr_terminal_fingerprint_v1
                SET state='revoked' WHERE id=100
            """)
        )

        test_rejection(
            "Missing target rejected",
            "Target fingerprint missing",
            physical_inventory=(9,10)
        )

        test_rejection(
            "Missing other employee fingerprint rejected",
            "Active ERP binding missing",
            physical_inventory=(8,9)
        )

        test_rejection(
            "Unfinished enrollment rejected",
            "Unfinished enrollment",
            mutation=lambda: db.execute("""
                INSERT INTO wccr_terminal_enrollment_intent_v1
                VALUES (1,1,'queued')
            """)
        )

        test_rejection(
            "Unresolved enrollment recovery rejected",
            "Unfinished enrollment",
            mutation=lambda: db.execute("""
                INSERT INTO wccr_terminal_enrollment_intent_v1
                VALUES (1,1,'recovery_required')
            """)
        )

        # Changed inventory must be rejected.
        db.execute("BEGIN IMMEDIATE")

        try:
            try:
                invoke(physical_inventory=(8,9,10,11))
            except ValueError:
                check(True, "Changed inventory rejected")
            else:
                raise RuntimeError("Changed inventory accepted")

            check(
                state() == ("approved", None),
                "Changed inventory did not consume approval"
            )
        finally:
            db.rollback()

        # Existing technical dispatch must remain unable
        # to delete a registered employee fingerprint.

        db.execute("BEGIN IMMEDIATE")

        try:
            try:
                legacy_dispatch(
                    db,
                    approval_id=approval_id,
                    context=context,
                    physical_inventory=(8,9,10),
                    authorize=authorize,
                )
            except ValueError:
                check(
                    True,
                    "Legacy technical dispatch blocks active binding"
                )
            else:
                raise RuntimeError(
                    "Legacy dispatch accepted active binding"
                )

            check(
                state() == ("approved", None),
                "Legacy dispatch did not consume approval"
            )

        finally:
            db.rollback()

        # Successful employee-specific dispatch.

        db.execute("BEGIN IMMEDIATE")

        result = invoke()

        check(
            result == {
                "approval_id": approval_id,
                "terminal_id": 1,
                "scanner_uid": "scanner1",
                "action": "delete_one",
                "target_id": 8,
                "before": (8,9,10),
                "expected_after": (9,10),
                "expires_at": 1300,
            },
            "Existing Android dispatch contract preserved"
        )

        check(
            state() == ("dispatched", 1100),
            "Approval consumed exactly once"
        )

        check(
            fingerprints() == original,
            "Active binding retained until physical confirmation"
        )

        rejected(
            "Repeated dispatch rejected",
            "Approval already used",
            invoke
        )

        check(
            state() == ("dispatched", 1100),
            "Repeated request did not change dispatch"
        )

        db.rollback()

        check(
            state() == ("approved", None),
            "Dispatch transaction rollback verified"
        )

        check(
            fingerprints() == original,
            "All employee fingerprint records preserved"
        )

        check(
            db.execute(
                "PRAGMA foreign_key_check"
            ).fetchall() == [],
            "Foreign key integrity"
        )

    finally:
        db.close()

    payload = source.encode("utf-8")

    staged = backup / target.name
    staged.write_bytes(payload)

    check(
        staged.read_bytes() == payload,
        "Staged source verified"
    )

    for relative, expected in protected.items():
        check(
            sha(root / relative) == expected,
            "Protected source unchanged: " + relative
        )

    with target.open("xb") as output:
        installed = True
        output.write(payload)

    check(
        target.read_bytes() == payload,
        "Installed source verified"
    )

    compile(target.read_bytes(), str(target), "exec")

    check(True, "Installed Python syntax")

    print("INSTALLED:", target)
    print("SHA256:", sha(target))
    print("PRODUCTION DATABASE MODIFIED: NO")
    print("LIVE DISPATCH ENABLED: NO")
    print("ERP RESTART REQUIRED: NO")
    print("RESULT: PASS")

except BaseException as error:

    if installed and target.exists():
        target.unlink()
        print("ROLLBACK: New module removed")

    print("FAIL:", repr(error))
    print("RESULT: FAIL")
    sys.exit(1)
