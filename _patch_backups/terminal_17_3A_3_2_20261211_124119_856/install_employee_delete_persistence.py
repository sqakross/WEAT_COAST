import sys
import sqlite3
import hashlib
import time
from pathlib import Path

root = Path(sys.argv[1])
backup = Path(sys.argv[2])

sys.path.insert(0, str(root))
sys.dont_write_bytecode = True

target = root / "services/terminal_employee_delete_persistence_v1.py"

protected = {
    "services/terminal_employee_delete_policy_v1.py":
        "02790F29378DAE0BFD2E0D7F2B3FAD829DF41E6C3F44CC3378EFC5EE7006EAD3",
    "services/terminal_employee_delete_approval_v1.py":
        "20EB03CA36573CBDC73B4AC6F5F31BE68D74E90271CA3B217DCF3AC1F0075E1D",
    "services/terminal_employee_delete_storage_v1.py":
        "7FAFDF722865E43668A83190DB1C9D84FF718C08DB0382D4C6FD4A666DA2E2CE",
    "services/terminal_maintenance_approval_v1.py":
        "B80449CFBFD50250096DC085BDDDCBE5A2863BFB9E1F68645BCFB47BA08E459F",
    "services/terminal_maintenance_schema_v1.py":
        "4E5A972D57FDC1A1A38761E8FF421815E89C406A9CE2B96DC024BB6F65708D92",
    "services/terminal_maintenance_recovery_v1.py":
        "3F7CD4845158585CCE14019DC2F0A4A4CD71B4D896609D3045BBE6A6FDA4AE06",
}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()

def check(condition, message):
    if not condition:
        raise RuntimeError(message)
    print("PASS:", message)

source = '''"""Atomic employee fingerprint deletion approval storage.

Staged service. Do not expose through HTTP until dispatch,
confirmation, recovery and attendance guards are installed.
"""

from services.terminal_employee_delete_approval_v1 import (
    prepare_employee_delete,
)

from services.terminal_employee_delete_storage_v1 import (
    TABLE as EMPLOYEE_TABLE,
)

from services.terminal_maintenance_approval_v1 import (
    TABLE as APPROVAL_TABLE,
    transaction,
    encode,
)

def store_employee_delete(
    db, *,
    actor_id,
    terminal_id,
    user_id,
    finger_slot,
    target_id,
    snapshot_request_id,
    reason,
):
    transaction(db)

    if db.execute(
        "PRAGMA recursive_triggers"
    ).fetchone()[0] != 1:
        raise RuntimeError("Recursive triggers required")

    db.execute("SAVEPOINT employee_delete_store_v1")

    try:
        plan = prepare_employee_delete(
            db,
            actor_id=actor_id,
            terminal_id=terminal_id,
            user_id=user_id,
            finger_slot=finger_slot,
            target_id=target_id,
            snapshot_request_id=snapshot_request_id,
            reason=reason,
        )

        if (
            plan["operation"] != "employee_delete"
            or plan["state"] != "prepared"
            or plan["action"] != "delete_one"
            or plan["actor_id"] != actor_id
            or plan["terminal_id"] != terminal_id
            or plan["user_id"] != user_id
            or plan["finger_slot"] != finger_slot
            or plan["target_id"] != target_id
        ):
            raise RuntimeError("Prepared approval mismatch")

        db.execute(
            f"""
            INSERT INTO {APPROVAL_TABLE} (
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
                state
            )
            VALUES (
                ?,?,?,?,?,?,?,?,?,?,?,?,'approved'
            )
            """,
            (
                plan["approval_id"],
                plan["terminal_id"],
                plan["scanner_uid"],
                plan["key_id"],
                plan["actor_id"],
                plan["action"],
                plan["target_id"],
                encode(plan["before"]),
                encode(plan["expected_after"]),
                plan["reason"],
                plan["created_at"],
                plan["expires_at"],
            ),
        )

        db.execute(
            f"""
            INSERT INTO {EMPLOYEE_TABLE} (
                approval_id,
                binding_id,
                terminal_id,
                user_id,
                finger_slot,
                fingerprint_id,
                binding_verified_at,
                snapshot_request_id,
                created_at
            )
            VALUES (?,?,?,?,?,?,?,?,?)
            """,
            (
                plan["approval_id"],
                plan["binding_id"],
                plan["terminal_id"],
                plan["user_id"],
                plan["finger_slot"],
                plan["target_id"],
                plan["binding_verified_at"],
                plan["snapshot_request_id"],
                plan["created_at"],
            ),
        )

        result = {
            "approval_id": plan["approval_id"],
            "operation": "employee_delete",
            "state": "approved",
            "terminal_id": plan["terminal_id"],
            "user_id": plan["user_id"],
            "binding_id": plan["binding_id"],
            "finger_slot": plan["finger_slot"],
            "target_id": plan["target_id"],
            "expires_at": plan["expires_at"],
        }

    except BaseException:
        db.execute("ROLLBACK TO employee_delete_store_v1")
        db.execute("RELEASE employee_delete_store_v1")
        raise

    else:
        db.execute("RELEASE employee_delete_store_v1")
        return result
'''

installed = False

print("=" * 80)
print("WCCR TERMINAL - STEP 17.3A.3.2")
print("ATOMIC EMPLOYEE DELETE APPROVAL STORAGE")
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
        decode,
    )

    namespace = {}

    exec(
        compile(source, str(target), "exec"),
        namespace
    )

    check(True, "Candidate syntax and real imports")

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

        db.commit()

        check(True, "Actual maintenance and employee storage schema")

        now = int(time.time())

        prepared = {
            "approval_id": "a" * 64,
            "operation": "employee_delete",
            "state": "prepared",
            "actor_id": 1,
            "terminal_id": 1,
            "user_id": 10,
            "binding_id": 100,
            "binding_verified_at": "verified1",
            "finger_slot": 1,
            "target_id": 8,
            "scanner_uid": "scanner1",
            "key_id": "key1",
            "snapshot_request_id": "snapshot1",
            "action": "delete_one",
            "before": (8,9,10),
            "expected_after": (9,10),
            "reason": "Employee fingerprint deletion",
            "created_at": now,
            "expires_at": now + 300,
        }

        arguments = {
            "actor_id": 1,
            "terminal_id": 1,
            "user_id": 10,
            "finger_slot": 1,
            "target_id": 8,
            "snapshot_request_id": "snapshot1",
            "reason": "Employee fingerprint deletion",
        }

        prepare_calls = []

        def fake_prepare(connection, **kwargs):
            check(
                connection is db and kwargs == arguments,
                "Exact request passed to approval preparation"
            )

            prepare_calls.append(kwargs)

            return dict(prepared)

        namespace["prepare_employee_delete"] = fake_prepare

        store = namespace["store_employee_delete"]

        def counts():
            return (
                db.execute(
                    f"SELECT COUNT(*) FROM {APPROVAL_TABLE}"
                ).fetchone()[0],
                db.execute(
                    f"SELECT COUNT(*) FROM {EMPLOYEE_TABLE}"
                ).fetchone()[0],
            )

        def fingerprints():
            return db.execute("""
                SELECT *
                FROM wccr_terminal_fingerprint_v1
                ORDER BY id
            """).fetchall()

        original = fingerprints()

        db.execute("BEGIN IMMEDIATE")

        result = store(db, **arguments)

        check(
            result["state"] == "approved"
            and result["binding_id"] == 100
            and result["target_id"] == 8,
            "Correct stored approval result"
        )

        check(
            counts() == (1,1),
            "Both approval records stored"
        )

        row = db.execute(
            f"""
            SELECT action,target_id,before_json,after_json,state
            FROM {APPROVAL_TABLE}
            """
        ).fetchone()

        check(
            row[0] == "delete_one"
            and row[1] == 8
            and decode(row[2]) == (8,9,10)
            and decode(row[3]) == (9,10)
            and row[4] == "approved",
            "Exact physical inventory plan preserved"
        )

        check(
            db.execute(
                f"""
                SELECT binding_id,user_id,finger_slot,fingerprint_id
                FROM {EMPLOYEE_TABLE}
                """
            ).fetchone() == (100,10,1,8),
            "Exact employee identity persisted"
        )

        check(
            fingerprints() == original,
            "All fingerprint bindings unchanged"
        )

        check(
            db.in_transaction,
            "Caller transaction remains active"
        )

        db.rollback()

        check(
            counts() == (0,0),
            "Caller rollback removes both approval records"
        )

        # Inject failure during second INSERT.
        # First INSERT must be rolled back automatically.

        db.execute("BEGIN IMMEDIATE")

        db.execute(
            f"""
            CREATE TEMP TRIGGER injected_employee_storage_failure
            BEFORE INSERT ON {EMPLOYEE_TABLE}
            BEGIN
                SELECT RAISE(ABORT,'Injected storage failure');
            END
            """
        )

        try:
            store(db, **arguments)
        except sqlite3.IntegrityError as error:
            check(
                "Injected storage failure" in str(error),
                "Second INSERT failure detected"
            )
        else:
            raise RuntimeError("Injected failure accepted")

        check(
            counts() == (0,0),
            "Atomic rollback prevents orphan maintenance approval"
        )

        check(
            db.in_transaction,
            "Outer transaction preserved after failure"
        )

        db.rollback()

        # Attempt a mismatched employee binding.

        db.execute("BEGIN IMMEDIATE")

        prepared["binding_id"] = 101

        try:
            store(db, **arguments)
        except sqlite3.IntegrityError:
            check(True, "Wrong binding rejected")
        else:
            raise RuntimeError("Wrong binding accepted")

        check(
            counts() == (0,0),
            "Wrong binding leaves no approval records"
        )

        prepared["binding_id"] = 100

        db.rollback()

        # Reject an altered preparation result.

        db.execute("BEGIN IMMEDIATE")

        prepared["user_id"] = 20

        try:
            store(db, **arguments)
        except RuntimeError as error:
            check(
                "Prepared approval mismatch" in str(error),
                "Changed employee rejected before storage"
            )
        else:
            raise RuntimeError("Changed employee accepted")

        check(
            counts() == (0,0),
            "Changed employee leaves no approval records"
        )

        prepared["user_id"] = 10

        db.rollback()

        # Verify duplicate approval rejection.

        db.execute("BEGIN IMMEDIATE")

        store(db, **arguments)

        try:
            store(db, **arguments)
        except sqlite3.IntegrityError:
            check(True, "Duplicate approval rejected")
        else:
            raise RuntimeError("Duplicate approval accepted")

        check(
            counts() == (1,1),
            "Original approval preserved after duplicate attempt"
        )

        check(
            fingerprints() == original,
            "Fingerprint records preserved in every test"
        )

        check(
            db.execute("PRAGMA foreign_key_check").fetchall() == [],
            "Foreign key integrity"
        )

        db.rollback()

        check(
            counts() == (0,0),
            "Final rollback verified"
        )

        check(
            len(prepare_calls) == 6,
            "Every storage attempt invokes preparation"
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
