import sys
import sqlite3
import hashlib
from pathlib import Path

root = Path(sys.argv[1])
backup = Path(sys.argv[2])

sys.path.insert(0, str(root))
sys.dont_write_bytecode = True

target = root / "services/terminal_employee_delete_confirmation_v1.py"

protected = {
    "services/terminal_employee_delete_dispatch_v1.py":
        "1A69019AD502FEB8C514C9B5C0D3B09BE9434E9911A88A73BAC5FF697CD7ABE5",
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
    "migrations/versions/wccrterminal01_fingerprint_terminal_v1.py":
        "B1BE9D86AD0A268DA953363FB3B5B70C7F916797CBE9EB86FD9DF46658376CF7",
}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()

def check(condition, message):
    if not condition:
        raise RuntimeError(message)
    print("PASS:", message)

source = '''"""Employee fingerprint deletion confirmation V1.

Only verified physical inventory may authorize binding revocation.
Staged until HTTP, recovery and attendance integration.
"""

from datetime import datetime, timezone

from services.terminal_employee_delete_dispatch_v1 import (
    load_employee_identity,
    require_active_binding,
)

from services.terminal_maintenance_policy_v1 import (
    require,
    inventory,
    verify_after,
)

from services.terminal_maintenance_approval_v1 import (
    TABLE as APPROVAL_TABLE,
    transaction,
    load,
    match_context,
    decode,
)


def require_confirmation_inventory(
    db, approval, employee, physical_inventory
):
    actual = inventory(physical_inventory)

    expected = decode(approval["after_json"])
    before = decode(approval["before_json"])
    target = employee["fingerprint_id"]

    require(
        target in before
        and expected == tuple(
            item for item in before if item != target
        ),
        "Invalid employee deletion inventory plan"
    )

    if actual != expected:
        return False

    verify_after(
        {"expected_after": expected},
        actual,
    )

    rows = db.execute(
        """
        SELECT id,fingerprint_id,state,verified_at
        FROM wccr_terminal_fingerprint_v1
        WHERE terminal_id=?
          AND state!='revoked'
        """,
        (employee["terminal_id"],)
    ).fetchall()

    for binding_id, fingerprint_id, state, verified_at in rows:
        if binding_id == employee["binding_id"]:
            continue

        if (
            state != "active"
            or verified_at is None
            or fingerprint_id not in actual
        ):
            return False

    return True


def revoke_confirmed_binding(
    db, approval, employee, now
):
    transaction(db)

    require_active_binding(
        db, approval, employee
    )

    timestamp = datetime.fromtimestamp(
        now, timezone.utc
    ).isoformat()

    updated = db.execute(
        """
        UPDATE wccr_terminal_fingerprint_v1
        SET state='revoked',
            revoked_at=?
        WHERE id=?
          AND terminal_id=?
          AND user_id=?
          AND finger_slot=?
          AND fingerprint_id=?
          AND state='active'
          AND verified_at=?
        """,
        (
            timestamp,
            employee["binding_id"],
            employee["terminal_id"],
            employee["user_id"],
            employee["finger_slot"],
            employee["fingerprint_id"],
            employee["binding_verified_at"],
        )
    )

    require(
        updated.rowcount == 1,
        "Employee binding revocation failed"
    )

    audit_reason = (
        "Physical fingerprint deletion confirmed; "
        "approval=" + approval["approval_id"]
        + "; binding=" + str(employee["binding_id"])
        + "; slot=" + str(employee["finger_slot"])
        + "; fingerprint=" + str(employee["fingerprint_id"])
        + "; reason=" + approval["reason"]
    )

    db.execute(
        """
        INSERT INTO wccr_terminal_audit_v1 (
            terminal_id,
            actor_user_id,
            target_user_id,
            action,
            reason,
            created_at
        )
        VALUES (?,?,?,?,?,?)
        """,
        (
            employee["terminal_id"],
            approval["actor_id"],
            employee["user_id"],
            "employee_fingerprint_deleted",
            audit_reason,
            timestamp,
        )
    )


def complete_employee_delete(
    db, *,
    approval_id,
    context,
    physical_inventory,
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
        "MAINTENANCE_CONFIRM"
    )

    require(
        approval["state"] == "dispatched",
        "Operation not dispatched"
    )

    require(
        approval["dispatched_at"] is not None
        and now >= approval["dispatched_at"],
        "Invalid confirmation time"
    )

    employee = load_employee_identity(
        db, approval_id
    )

    require_active_binding(
        db, approval, employee
    )

    db.execute("SAVEPOINT employee_delete_confirm_v1")

    try:
        verified = require_confirmation_inventory(
            db,
            approval,
            employee,
            physical_inventory,
        )

        if not verified:
            updated = db.execute(
                f"""
                UPDATE {APPROVAL_TABLE}
                SET state='recovery_required'
                WHERE approval_id=?
                  AND state='dispatched'
                """,
                (approval_id,)
            )

            require(
                updated.rowcount == 1,
                "Recovery transition failed"
            )

            result = {
                "state": "recovery_required",
            }

        else:
            revoke_confirmed_binding(
                db,
                approval,
                employee,
                now,
            )

            updated = db.execute(
                f"""
                UPDATE {APPROVAL_TABLE}
                SET state='completed',
                    completed_at=?
                WHERE approval_id=?
                  AND state='dispatched'
                """,
                (now, approval_id)
            )

            require(
                updated.rowcount == 1,
                "Completion failed"
            )

            result = {
                "state": "completed",
                "approval_id": approval_id,
                "terminal_id": approval["terminal_id"],
            }

    except BaseException:
        db.execute(
            "ROLLBACK TO employee_delete_confirm_v1"
        )
        db.execute(
            "RELEASE employee_delete_confirm_v1"
        )
        raise

    else:
        db.execute(
            "RELEASE employee_delete_confirm_v1"
        )
        return result
'''

installed = False

print("=" * 80)
print("WCCR TERMINAL - STEP 17.3A.4.1")
print("PHYSICAL CONFIRMATION AND BINDING REVOCATION")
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

    import ast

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

    from services.terminal_employee_delete_dispatch_v1 import (
        dispatch_employee_delete,
    )

    namespace = {}

    exec(
        compile(source, str(target), "exec"),
        namespace
    )

    complete = namespace["complete_employee_delete"]

    check(True, "Candidate syntax and real imports")

    migration = root / (
        "migrations/versions/"
        "wccrterminal01_fingerprint_terminal_v1.py"
    )

    tree = ast.parse(
        migration.read_text(encoding="utf-8-sig")
    )

    schema_nodes = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(item, ast.Name)
            and item.id == "SCHEMA"
            for item in node.targets
        )
    ]

    check(
        len(schema_nodes) == 1,
        "Original fingerprint schema located"
    )

    fingerprint_schema = ast.literal_eval(
        schema_nodes[0]
    )

    db = sqlite3.connect(":memory:")

    try:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA recursive_triggers=ON")

        db.execute("""
            CREATE TABLE "user" (
                id INTEGER PRIMARY KEY
            )
        """)

        db.execute("""
            CREATE TABLE wccr_terminal_enrollment_intent_v1 (
                id INTEGER PRIMARY KEY,
                terminal_id INTEGER NOT NULL,
                state TEXT NOT NULL
            )
        """)

        db.execute("BEGIN IMMEDIATE")

        for statement in fingerprint_schema:
            db.execute(statement)

        db.execute(SCHEMA)
        db.execute(INDEX)

        install_schema(db)

        db.execute("""
            INSERT INTO "user"
            VALUES (1),(10),(20)
        """)

        db.execute("""
            INSERT INTO wccr_terminals_v1 (
                id,terminal_uid,display_name,
                scanner_uid,enabled
            )
            VALUES (
                1,'terminal1','Test Terminal',
                'scanner1',1
            )
        """)

        for binding_id, user_id, slot, fid in (
            (100,10,1,8),
            (101,10,2,9),
            (102,20,1,10),
        ):
            db.execute(
                """
                INSERT INTO wccr_terminal_fingerprint_v1 (
                    id,terminal_id,user_id,
                    fingerprint_id,finger_slot,
                    created_by
                )
                VALUES (?,1,?,?,?,1)
                """,
                (binding_id,user_id,fid,slot)
            )

            db.execute(
                """
                UPDATE wccr_terminal_fingerprint_v1
                SET state='active',
                    verified_at=?
                WHERE id=?
                """,
                ("verified" + str(binding_id),binding_id)
            )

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
                "verified100","snapshot1",1000,
            )
        )

        dispatch_employee_delete(
            db,
            approval_id=approval_id,
            context={
                "terminal_id": 1,
                "scanner_uid": "scanner1",
                "key_id": "key1",
                "action": "MAINTENANCE_DISPATCH",
                "accepted_at": 1100,
            },
            physical_inventory=(8,9,10),
            authorize=lambda *args: True,
        )

        db.commit()

        check(
            True,
            "Original fingerprint schema and real dispatch verified"
        )

        context = {
            "terminal_id": 1,
            "scanner_uid": "scanner1",
            "key_id": "key1",
            "action": "MAINTENANCE_CONFIRM",
            "accepted_at": 1150,
        }

        def invoke(**overrides):
            arguments = {
                "approval_id": approval_id,
                "context": dict(context),
                "physical_inventory": (9,10),
            }

            arguments.update(overrides)

            return complete(db, **arguments)

        def bindings():
            return db.execute("""
                SELECT *
                FROM wccr_terminal_fingerprint_v1
                ORDER BY id
            """).fetchall()

        def approval_state():
            return db.execute(
                f"""
                SELECT state,completed_at
                FROM {APPROVAL_TABLE}
                WHERE approval_id=?
                """,
                (approval_id,)
            ).fetchone()

        def audit_count():
            return db.execute("""
                SELECT COUNT(*)
                FROM wccr_terminal_audit_v1
            """).fetchone()[0]

        original = bindings()

        def unchanged():
            check(
                bindings() == original,
                "All fingerprint bindings preserved"
            )

            check(
                audit_count() == 0,
                "No false deletion audit"
            )

        def rejected(message, operation):
            try:
                operation()
            except ValueError as error:
                check(True, message + ": " + str(error))
            else:
                raise RuntimeError(
                    "Unexpected acceptance: " + message
                )

        for name, changes in (
            ("Wrong terminal", {"terminal_id": 2}),
            ("Wrong scanner", {"scanner_uid": "other"}),
            ("Wrong key", {"key_id": "other"}),
            ("Wrong action", {"action": "MAINTENANCE_DISPATCH"}),
            ("Premature confirmation", {"accepted_at": 1099}),
        ):
            db.execute("BEGIN IMMEDIATE")

            try:
                rejected(
                    name + " rejected",
                    lambda: invoke(
                        context=dict(context, **changes)
                    )
                )

                check(
                    approval_state() == ("dispatched",None),
                    "Approval remains dispatched"
                )

                unchanged()

            finally:
                db.rollback()

        # Physical target remains, another fingerprint
        # disappears, or unexpected fingerprint appears.

        for name, actual in (
            ("Target still present", (8,9,10)),
            ("Other employee missing", (9,)),
            ("Second employee finger missing", (10,)),
            ("Unexpected fingerprint", (9,10,11)),
            ("Unexpected empty scanner", ()),
        ):
            db.execute("BEGIN IMMEDIATE")

            try:
                result = invoke(
                    physical_inventory=actual
                )

                check(
                    result == {
                        "state": "recovery_required"
                    },
                    name + " requires recovery"
                )

                check(
                    approval_state() == (
                        "recovery_required",None
                    ),
                    "Recovery state persisted"
                )

                unchanged()

            finally:
                db.rollback()

        # Inject audit failure after binding update.

        db.execute("BEGIN IMMEDIATE")

        db.execute("""
            CREATE TEMP TRIGGER injected_audit_failure
            BEFORE INSERT ON wccr_terminal_audit_v1
            BEGIN
                SELECT RAISE(ABORT,'Injected audit failure');
            END
        """)

        try:
            invoke()
        except sqlite3.IntegrityError as error:
            check(
                "Injected audit failure" in str(error),
                "Audit failure detected"
            )
        else:
            raise RuntimeError("Audit failure accepted")

        unchanged()

        check(
            approval_state() == ("dispatched",None),
            "Audit failure rolled back binding revocation"
        )

        db.rollback()

        # Inject completion failure after audit insertion.

        db.execute("BEGIN IMMEDIATE")

        db.execute(
            f"""
            CREATE TEMP TRIGGER injected_completion_failure
            BEFORE UPDATE ON {APPROVAL_TABLE}
            WHEN NEW.state='completed'
            BEGIN
                SELECT RAISE(
                    ABORT,'Injected completion failure'
                );
            END
            """
        )

        try:
            invoke()
        except sqlite3.IntegrityError as error:
            check(
                "Injected completion failure" in str(error),
                "Completion failure detected"
            )
        else:
            raise RuntimeError("Completion failure accepted")

        unchanged()

        check(
            approval_state() == ("dispatched",None),
            "Completion failure rolled back binding and audit"
        )

        db.rollback()

        # Valid physical confirmation.

        db.execute("BEGIN IMMEDIATE")

        result = invoke()

        check(
            result == {
                "state": "completed",
                "approval_id": approval_id,
                "terminal_id": 1,
            },
            "Existing Android confirmation contract preserved"
        )

        check(
            approval_state() == ("completed",1150),
            "Approval completed"
        )

        row = db.execute("""
            SELECT state,revoked_at
            FROM wccr_terminal_fingerprint_v1
            WHERE id=100
        """).fetchone()

        check(
            row[0] == "revoked"
            and row[1] is not None,
            "Exact target binding revoked"
        )

        check(
            bindings()[1:] == original[1:],
            "Second finger and other employee unchanged"
        )

        check(
            len(bindings()) == 3,
            "Fingerprint history preserved"
        )

        audit = db.execute("""
            SELECT terminal_id,actor_user_id,
                   target_user_id,action,reason
            FROM wccr_terminal_audit_v1
        """).fetchall()

        check(
            len(audit) == 1
            and audit[0][:4] == (
                1,1,10,"employee_fingerprint_deleted"
            )
            and approval_id in audit[0][4]
            and "binding=100" in audit[0][4],
            "Exact employee deletion audit recorded"
        )

        rejected(
            "Repeated confirmation rejected",
            invoke
        )

        check(
            audit_count() == 1,
            "No duplicate audit"
        )

        check(
            db.execute(
                "PRAGMA foreign_key_check"
            ).fetchall() == [],
            "Foreign key integrity"
        )

        db.rollback()

        unchanged()

        check(
            approval_state() == ("dispatched",None),
            "Caller rollback restores complete original state"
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
