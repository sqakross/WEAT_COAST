import sys
import sqlite3
import hashlib
from pathlib import Path

root = Path(sys.argv[1])
backup = Path(sys.argv[2])

sys.path.insert(0, str(root))
sys.dont_write_bytecode = True

target = root / "services/terminal_employee_delete_attendance_v1.py"

protected = {
    "services/terminal_employee_delete_storage_v1.py":
        "7FAFDF722865E43668A83190DB1C9D84FF718C08DB0382D4C6FD4A666DA2E2CE",
    "services/terminal_employee_delete_persistence_v1.py":
        "B385E432434307F628EFCBDF3E569F2830C7E7C1D61C44B437F16C8B43AC9E9A",
    "services/terminal_employee_delete_dispatch_v1.py":
        "1A69019AD502FEB8C514C9B5C0D3B09BE9434E9911A88A73BAC5FF697CD7ABE5",
    "services/terminal_employee_delete_confirmation_v1.py":
        "3595FAF8AD08292E96D676B2AD6588D15300734F213832310613ED4E0D5106D0",
    "services/terminal_employee_delete_recovery_v1.py":
        "916CD8DC90B11F0FFB27E18BB0DCD895AE462C6DCF2898430E6FEDCEA295BB11",
    "services/terminal_maintenance_approval_v1.py":
        "B80449CFBFD50250096DC085BDDDCBE5A2863BFB9E1F68645BCFB47BA08E459F",
    "services/terminal_transaction_v1.py":
        "8866ACE2683CEC80ABB5BEB2483F816104DCA6DEFE430C03CE7EAE664913EB0A",
    "services/terminal_storage_v1.py":
        "E3A5FA141BC6C2220D9D7602141EB6DAEAADFC0FCF85629EAA9941613A0C95F7",
}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()

def check(condition, message):
    if not condition:
        raise RuntimeError(message)
    print("PASS:", message)

source = '''"""Employee fingerprint deletion attendance guard.

Must run inside the same database transaction as attendance
admission, before creating or modifying an attendance session.

No attendance records are modified by this module.
"""

from services.terminal_employee_delete_storage_v1 import (
    TABLE as EMPLOYEE_TABLE,
)

from services.terminal_maintenance_approval_v1 import (
    TABLE as APPROVAL_TABLE,
    transaction,
)

from services.terminal_maintenance_policy_v1 import (
    require,
    identity,
)


BLOCKING_STATES = (
    "approved",
    "dispatched",
    "recovery_required",
)


class EmployeeFingerprintMaintenanceRequired(ValueError):
    """Employee biometric attendance temporarily unavailable."""


def employee_delete_block(db, *, user_id):
    transaction(db)

    user_id = identity(user_id)

    require(
        db.execute(
            "PRAGMA recursive_triggers"
        ).fetchone()[0] == 1,
        "Recursive triggers required"
    )

    row = db.execute(
        f"""
        SELECT
            a.approval_id,
            a.state,
            e.terminal_id,
            e.finger_slot,
            e.fingerprint_id
        FROM {EMPLOYEE_TABLE} e
        JOIN {APPROVAL_TABLE} a
          ON a.approval_id=e.approval_id
        WHERE e.user_id=?
          AND a.state IN (
              'approved',
              'dispatched',
              'recovery_required'
          )
        ORDER BY
            CASE a.state
                WHEN 'recovery_required' THEN 0
                WHEN 'dispatched' THEN 1
                ELSE 2
            END,
            a.created_at,
            a.approval_id
        LIMIT 1
        """,
        (user_id,)
    ).fetchone()

    if row is None:
        return None

    return {
        "approval_id": row[0],
        "state": row[1],
        "terminal_id": row[2],
        "finger_slot": row[3],
        "fingerprint_id": row[4],
    }


def require_employee_attendance_allowed(db, *, user_id):
    blocked = employee_delete_block(
        db,
        user_id=user_id,
    )

    if blocked is not None:
        raise EmployeeFingerprintMaintenanceRequired(
            "Fingerprint maintenance in progress. "
            "Please contact your administrator."
        )

    return True
'''

installed = False

print("=" * 80)
print("WCCR TERMINAL - STEP 17.3A.4.3")
print("EMPLOYEE DELETE ATTENDANCE GUARD")
print("MODE: SOURCE INSTALL + ISOLATED SQLITE TEST")
print("PRODUCTION DATABASE MODIFIED: NO")
print("LIVE ATTENDANCE INTEGRATION: NO")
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
    )

    namespace = {}

    exec(
        compile(source, str(target), "exec"),
        namespace
    )

    check(True, "Candidate syntax and real imports")

    guard = namespace[
        "require_employee_attendance_allowed"
    ]

    projection = namespace[
        "employee_delete_block"
    ]

    blocked_error = namespace[
        "EmployeeFingerprintMaintenanceRequired"
    ]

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

            INSERT INTO "user"
            VALUES (1),(10),(20),(30);

            INSERT INTO wccr_terminals_v1
            VALUES (1),(2);

            INSERT INTO wccr_terminal_fingerprint_v1
            VALUES
                (100,1,10,1,8,'active','verified1'),
                (101,2,10,2,9,'active','verified2'),
                (102,1,20,1,10,'active','verified3'),
                (103,2,30,1,11,'active','verified4');
        """)

        db.execute("BEGIN IMMEDIATE")

        db.execute(SCHEMA)
        db.execute(INDEX)

        install_schema(db)

        db.commit()

        check(True, "Actual approval and employee storage schemas")

        def fingerprints():
            return db.execute("""
                SELECT *
                FROM wccr_terminal_fingerprint_v1
                ORDER BY id
            """).fetchall()

        original = fingerprints()

        def insert_approval(
            approval_id,
            terminal_id,
            target_id,
            before,
            after,
        ):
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
                    approval_id,
                    terminal_id,
                    "scanner" + str(terminal_id),
                    "key" + str(terminal_id),
                    1,
                    "delete_one",
                    target_id,
                    encode(before),
                    encode(after),
                    "Employee fingerprint deletion",
                    1000,
                    1300,
                )
            )

        def insert_employee(
            approval_id,
            binding_id,
            terminal_id,
            user_id,
            slot,
            fid,
            verified_at,
        ):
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
                    approval_id,
                    binding_id,
                    terminal_id,
                    user_id,
                    slot,
                    fid,
                    verified_at,
                    "snapshot1",
                    1000,
                )
            )

        def expect_allowed(user_id, message):
            check(
                guard(db, user_id=user_id) is True,
                message
            )

        def expect_blocked(user_id, message):
            try:
                guard(db, user_id=user_id)
            except blocked_error as error:
                check(
                    "Fingerprint maintenance in progress"
                    in str(error),
                    message
                )
            else:
                raise RuntimeError(
                    "Attendance incorrectly allowed: " + message
                )

        def set_state(approval_id, state):
            if state == "dispatched":
                db.execute(
                    f"""
                    UPDATE {APPROVAL_TABLE}
                    SET state='dispatched',
                        dispatched_at=1100
                    WHERE approval_id=?
                    """,
                    (approval_id,)
                )

            elif state == "completed":
                db.execute(
                    f"""
                    UPDATE {APPROVAL_TABLE}
                    SET state='completed',
                        completed_at=1200
                    WHERE approval_id=?
                    """,
                    (approval_id,)
                )

            else:
                db.execute(
                    f"""
                    UPDATE {APPROVAL_TABLE}
                    SET state=?
                    WHERE approval_id=?
                    """,
                    (state,approval_id)
                )

        approval_id = "a" * 64

        # No pending maintenance.

        db.execute("BEGIN IMMEDIATE")

        expect_allowed(10, "Normal employee attendance allowed")
        expect_allowed(20, "Other employee attendance allowed")
        expect_allowed(30, "Second terminal attendance allowed")

        check(
            projection(db,user_id=10) is None,
            "No false maintenance status"
        )

        db.rollback()

        # Employee-specific maintenance.

        db.execute("BEGIN IMMEDIATE")

        insert_approval(
            approval_id,1,8,(8,10),(10,)
        )

        insert_employee(
            approval_id,100,1,10,1,8,"verified1"
        )

        expect_blocked(
            10,
            "Approved deletion blocks employee attendance"
        )

        expect_allowed(
            20,
            "Other employee on same terminal unaffected"
        )

        expect_allowed(
            30,
            "Other employee on second terminal unaffected"
        )

        check(
            projection(db,user_id=10) == {
                "approval_id": approval_id,
                "state": "approved",
                "terminal_id": 1,
                "finger_slot": 1,
                "fingerprint_id": 8,
            },
            "Exact employee maintenance status"
        )

        set_state(approval_id,"dispatched")

        expect_blocked(
            10,
            "Dispatched deletion blocks employee attendance"
        )

        set_state(approval_id,"recovery_required")

        expect_blocked(
            10,
            "Recovery Required blocks employee attendance"
        )

        expect_allowed(
            20,
            "Recovery does not block unrelated employee"
        )

        check(
            fingerprints() == original,
            "Attendance guard does not modify fingerprints"
        )

        db.rollback()

        # Completed deletion releases the guard.
        # Existing attendance binding validation remains separate.

        db.execute("BEGIN IMMEDIATE")

        insert_approval(
            approval_id,1,8,(8,10),(10,)
        )

        insert_employee(
            approval_id,100,1,10,1,8,"verified1"
        )

        set_state(approval_id,"dispatched")

        db.execute("""
            UPDATE wccr_terminal_fingerprint_v1
            SET state='revoked'
            WHERE id=100
        """)

        set_state(approval_id,"completed")

        expect_allowed(
            10,
            "Completed deletion releases maintenance guard"
        )

        db.rollback()

        # Expired approval releases the guard only after
        # the approval state has actually been changed.

        db.execute("BEGIN IMMEDIATE")

        insert_approval(
            approval_id,1,8,(8,10),(10,)
        )

        insert_employee(
            approval_id,100,1,10,1,8,"verified1"
        )

        expect_blocked(
            10,
            "Unexpired-state approval remains blocked"
        )

        set_state(approval_id,"expired")

        expect_allowed(
            10,
            "Expired approval releases maintenance guard"
        )

        db.rollback()

        # Multiple operations for the same employee:
        # completion of one must not release another.

        db.execute("BEGIN IMMEDIATE")

        second_id = "b" * 64

        insert_approval(
            approval_id,1,8,(8,10),(10,)
        )

        insert_employee(
            approval_id,100,1,10,1,8,"verified1"
        )

        insert_approval(
            second_id,2,9,(9,11),(11,)
        )

        insert_employee(
            second_id,101,2,10,2,9,"verified2"
        )

        set_state(approval_id,"expired")

        expect_blocked(
            10,
            "Another terminal's pending deletion retains guard"
        )

        set_state(second_id,"expired")

        expect_allowed(
            10,
            "All resolved operations release guard"
        )

        db.rollback()

        # Technical scanner maintenance has no employee
        # sidecar and must not create an employee-specific lock.

        db.execute("BEGIN IMMEDIATE")

        insert_approval(
            approval_id,1,99,(8,10,99),(8,10)
        )

        expect_allowed(
            10,
            "Technical maintenance creates no employee-specific lock"
        )

        expect_allowed(
            20,
            "Unassigned fingerprint operation does not block employee"
        )

        db.rollback()

        # Missing transaction must fail closed.

        try:
            guard(db,user_id=10)
        except (ValueError,RuntimeError):
            check(True, "Missing transaction rejected")
        else:
            raise RuntimeError("Missing transaction accepted")

        # Invalid employee identities must be rejected.

        db.execute("BEGIN IMMEDIATE")

        for invalid in (None,0,-1,True,"10"):
            try:
                guard(db,user_id=invalid)
            except (ValueError,TypeError):
                check(
                    True,
                    "Invalid employee identity rejected: "
                    + repr(invalid)
                )
            else:
                raise RuntimeError(
                    "Invalid employee identity accepted"
                )

        db.rollback()

        # Missing schema must never silently allow attendance.

        missing = sqlite3.connect(":memory:")

        try:
            missing.execute("PRAGMA foreign_keys=ON")
            missing.execute("PRAGMA recursive_triggers=ON")
            missing.execute("BEGIN IMMEDIATE")

            try:
                guard(missing,user_id=10)
            except sqlite3.OperationalError:
                check(True, "Missing storage schema fails closed")
            else:
                raise RuntimeError(
                    "Missing storage schema allowed attendance"
                )

        finally:
            missing.close()

        check(
            fingerprints() == original,
            "Original fingerprint records preserved"
        )

        check(
            db.execute(
                f"SELECT COUNT(*) FROM {APPROVAL_TABLE}"
            ).fetchone()[0] == 0,
            "All isolated approvals rolled back"
        )

        check(
            db.execute(
                f"SELECT COUNT(*) FROM {EMPLOYEE_TABLE}"
            ).fetchone()[0] == 0,
            "All isolated employee operations rolled back"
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
    print("LIVE ATTENDANCE INTEGRATION: NO")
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
