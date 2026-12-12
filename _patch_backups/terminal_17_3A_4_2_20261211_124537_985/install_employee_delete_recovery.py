import sys
import ast
import sqlite3
import hashlib
from pathlib import Path

root = Path(sys.argv[1])
backup = Path(sys.argv[2])

sys.path.insert(0, str(root))
sys.dont_write_bytecode = True

target = root / "services/terminal_employee_delete_recovery_v1.py"

protected = {
    "services/terminal_employee_delete_confirmation_v1.py":
        "3595FAF8AD08292E96D676B2AD6588D15300734F213832310613ED4E0D5106D0",
    "services/terminal_employee_delete_dispatch_v1.py":
        "1A69019AD502FEB8C514C9B5C0D3B09BE9434E9911A88A73BAC5FF697CD7ABE5",
    "services/terminal_employee_delete_storage_v1.py":
        "7FAFDF722865E43668A83190DB1C9D84FF718C08DB0382D4C6FD4A666DA2E2CE",
    "services/terminal_employee_delete_persistence_v1.py":
        "B385E432434307F628EFCBDF3E569F2830C7E7C1D61C44B437F16C8B43AC9E9A",
    "services/terminal_maintenance_approval_v1.py":
        "B80449CFBFD50250096DC085BDDDCBE5A2863BFB9E1F68645BCFB47BA08E459F",
    "services/terminal_maintenance_recovery_v1.py":
        "3F7CD4845158585CCE14019DC2F0A4A4CD71B4D896609D3045BBE6A6FDA4AE06",
    "services/terminal_maintenance_schema_v1.py":
        "4E5A972D57FDC1A1A38761E8FF421815E89C406A9CE2B96DC024BB6F65708D92",
    "migrations/versions/wccrterminal01_fingerprint_terminal_v1.py":
        "B1BE9D86AD0A268DA953363FB3B5B70C7F916797CBE9EB86FD9DF46658376CF7",
}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()

def check(condition, message):
    if not condition:
        raise RuntimeError(message)
    print("PASS:", message)

source = '''"""Employee fingerprint deletion recovery V1.

Reconciles verified physical inventory with an employee-specific
deletion approval. Never issues physical scanner commands.
Caller owns cryptographic admission and the outer transaction.
"""

from services.terminal_employee_delete_dispatch_v1 import (
    load_employee_identity,
    require_active_binding,
)

from services.terminal_employee_delete_confirmation_v1 import (
    require_confirmation_inventory,
    revoke_confirmed_binding,
)

from services.terminal_maintenance_policy_v1 import (
    require,
    identity,
    inventory,
)

from services.terminal_maintenance_approval_v1 import (
    TABLE,
    transaction,
    load,
    decode,
    match_context,
)

from services.terminal_maintenance_recovery_v1 import (
    reconcile as reconcile_maintenance,
)


def require_revoked_binding(db, approval, employee):
    require(
        approval["approval_id"] == employee["approval_id"]
        and approval["terminal_id"] == employee["terminal_id"]
        and approval["action"] == "delete_one"
        and approval["target_id"] == employee["fingerprint_id"]
        and approval["created_at"] == employee["created_at"],
        "Employee recovery identity mismatch"
    )

    rows = db.execute(
        """
        SELECT terminal_id,user_id,finger_slot,
               fingerprint_id,state,verified_at,revoked_at
        FROM wccr_terminal_fingerprint_v1
        WHERE id=?
        """,
        (employee["binding_id"],)
    ).fetchall()

    require(
        len(rows) == 1,
        "Completed employee binding missing"
    )

    row = tuple(rows[0])

    require(
        row[:6] == (
            employee["terminal_id"],
            employee["user_id"],
            employee["finger_slot"],
            employee["fingerprint_id"],
            "revoked",
            employee["binding_verified_at"],
        )
        and row[6] is not None,
        "Completed employee binding not revoked"
    )


def reconcile_employee_delete(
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
        "MAINTENANCE_RECONCILE"
    )

    require(
        approval["state"] in (
            "dispatched",
            "recovery_required",
            "completed",
        ),
        "Operation was not dispatched"
    )

    require(
        approval["dispatched_at"] is not None,
        "Missing dispatch timestamp"
    )

    issued_at = identity(
        context.get("issued_at")
    )

    require(
        approval["dispatched_at"] <= issued_at <= now,
        "Stale reconciliation evidence"
    )

    require(
        now-issued_at <= 60,
        "Reconciliation evidence expired"
    )

    employee = load_employee_identity(
        db, approval_id
    )

    actual = inventory(physical_inventory)

    if approval["state"] == "completed":
        require_revoked_binding(
            db, approval, employee
        )

        return reconcile_maintenance(
            db,
            approval_id=approval_id,
            context=context,
            physical_inventory=actual,
        )

    require_active_binding(
        db, approval, employee
    )

    db.execute(
        "SAVEPOINT employee_delete_recovery_v1"
    )

    try:
        verified = require_confirmation_inventory(
            db,
            approval,
            employee,
            actual,
        )

        if not verified:

            if approval["state"] == "dispatched":

                updated = db.execute(
                    f"""
                    UPDATE {TABLE}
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
                "approval_id": approval_id,
                "terminal_id": approval["terminal_id"],
            }

        else:

            revoke_confirmed_binding(
                db,
                approval,
                employee,
                now,
            )

            result = reconcile_maintenance(
                db,
                approval_id=approval_id,
                context=context,
                physical_inventory=actual,
            )

            require(
                result["state"] == "completed",
                "Employee recovery completion failed"
            )

    except BaseException:

        db.execute(
            "ROLLBACK TO employee_delete_recovery_v1"
        )

        db.execute(
            "RELEASE employee_delete_recovery_v1"
        )

        raise

    else:

        db.execute(
            "RELEASE employee_delete_recovery_v1"
        )

        return result
'''

installed = False

print("=" * 80)
print("WCCR TERMINAL - STEP 17.3A.4.2")
print("EMPLOYEE DELETE RECOVERY")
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
    )

    from services.terminal_maintenance_recovery_v1 import (
        RECOVERY_TABLE,
        RECOVERY_SCHEMA,
        RECOVERY_INSERT_GUARD,
        RECOVERY_UPDATE_GUARD,
        RECOVERY_DELETE_GUARD,
        STATE_GUARD_V2,
    )

    from services.terminal_employee_delete_dispatch_v1 import (
        dispatch_employee_delete,
    )

    from services.terminal_employee_delete_confirmation_v1 import (
        complete_employee_delete,
    )

    namespace = {}

    exec(
        compile(source, str(target), "exec"),
        namespace
    )

    reconcile = namespace["reconcile_employee_delete"]

    check(True, "Candidate syntax and real imports")

    migration = root / (
        "migrations/versions/"
        "wccrterminal01_fingerprint_terminal_v1.py"
    )

    tree = ast.parse(
        migration.read_text(encoding="utf-8-sig")
    )

    nodes = [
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
        len(nodes) == 1,
        "Original fingerprint schema located"
    )

    fingerprint_schema = ast.literal_eval(nodes[0])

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

        for statement in (
            RECOVERY_SCHEMA,
            RECOVERY_INSERT_GUARD,
            RECOVERY_UPDATE_GUARD,
            RECOVERY_DELETE_GUARD,
            STATE_GUARD_V2,
        ):
            db.execute(statement)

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
                (
                    "verified" + str(binding_id),
                    binding_id
                )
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
            "Original fingerprint and recovery schemas initialized"
        )

        context = {
            "terminal_id": 1,
            "scanner_uid": "scanner1",
            "key_id": "key1",
            "action": "MAINTENANCE_RECONCILE",
            "accepted_at": 1500,
            "issued_at": 1490,
        }

        def invoke(**overrides):
            arguments = {
                "approval_id": approval_id,
                "context": dict(context),
                "physical_inventory": (9,10),
            }

            arguments.update(overrides)

            return reconcile(db, **arguments)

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

        def receipt_count():
            return db.execute(
                f"SELECT COUNT(*) FROM {RECOVERY_TABLE}"
            ).fetchone()[0]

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

            check(
                receipt_count() == 0,
                "No false recovery receipt"
            )

        def rejected(message, operation):
            try:
                operation()
            except ValueError as error:
                check(
                    True,
                    message + ": " + str(error)
                )
            else:
                raise RuntimeError(
                    "Unexpected acceptance: " + message
                )

        for name, changes in (
            ("Wrong terminal", {"terminal_id": 2}),
            ("Wrong scanner", {"scanner_uid": "other"}),
            ("Wrong key", {"key_id": "other"}),
            ("Wrong action", {"action": "MAINTENANCE_CONFIRM"}),
            ("Pre-dispatch evidence", {"issued_at": 1099}),
            ("Expired evidence", {"issued_at": 1439}),
            ("Future evidence", {"issued_at": 1501}),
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
                    approval_state() == (
                        "dispatched",None
                    ),
                    "Original approval state preserved"
                )

                unchanged()

            finally:
                db.rollback()

        # Physical inventory mismatch must retain the
        # employee binding and recovery lock.

        for name, actual in (
            ("Target still present", (8,9,10)),
            ("Second finger missing", (10,)),
            ("Other employee missing", (9,)),
            ("Unexpected fingerprint", (9,10,11)),
            ("Empty scanner", ()),
        ):
            db.execute("BEGIN IMMEDIATE")

            try:
                result = invoke(
                    physical_inventory=actual
                )

                check(
                    result["state"] == "recovery_required",
                    name + " retains recovery lock"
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

        # Inject failure while creating the real recovery
        # receipt, after the employee binding is revoked.

        db.execute("BEGIN IMMEDIATE")

        db.execute(
            f"""
            CREATE TEMP TRIGGER injected_receipt_failure
            BEFORE INSERT ON {RECOVERY_TABLE}
            BEGIN
                SELECT RAISE(
                    ABORT,'Injected recovery receipt failure'
                );
            END
            """
        )

        try:
            invoke()
        except sqlite3.IntegrityError as error:
            check(
                "Injected recovery receipt failure" in str(error),
                "Recovery receipt failure detected"
            )
        else:
            raise RuntimeError(
                "Injected recovery receipt failure accepted"
            )

        unchanged()

        check(
            approval_state() == ("dispatched",None),
            "Receipt failure rolls back entire operation"
        )

        db.rollback()

        # Test recovery from an already persisted
        # recovery_required state.

        db.execute("BEGIN IMMEDIATE")

        result = invoke(
            physical_inventory=(8,9,10)
        )

        check(
            result["state"] == "recovery_required",
            "Initial mismatch enters recovery"
        )

        result = invoke()

        check(
            result == {
                "state": "completed",
                "approval_id": approval_id,
                "terminal_id": 1,
            },
            "Existing Android recovery contract preserved"
        )

        check(
            approval_state() == ("completed",1500),
            "Recovery approval completed"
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
            audit_count() == 1,
            "Exactly one employee deletion audit"
        )

        receipt = db.execute(
            f"""
            SELECT approval_id,terminal_id,
                   scanner_uid,key_id,
                   verified_at,inventory_json
            FROM {RECOVERY_TABLE}
            """
        ).fetchall()

        check(
            receipt == [(
                approval_id,1,"scanner1","key1",
                1500,encode((9,10))
            )],
            "Exact immutable recovery receipt created"
        )

        # Lost HTTP response: repeated signed recovery
        # must return completed without another revocation.

        repeated = invoke(
            context=dict(
                context,
                accepted_at=1510,
                issued_at=1505,
            )
        )

        check(
            repeated == result,
            "Repeated recovery returns completed"
        )

        check(
            audit_count() == 1
            and receipt_count() == 1,
            "Repeated recovery creates no duplicate records"
        )

        rejected(
            "Changed inventory after completion rejected",
            lambda: invoke(
                physical_inventory=(9,10,11)
            )
        )

        db.rollback()

        unchanged()

        check(
            approval_state() == ("dispatched",None),
            "Caller rollback restores original state"
        )

        # Direct recovery after a lost scanner acknowledgement.

        db.execute("BEGIN IMMEDIATE")

        result = invoke()

        check(
            result["state"] == "completed"
            and audit_count() == 1
            and receipt_count() == 1,
            "Lost acknowledgement recovered atomically"
        )

        db.rollback()

        # Recovery after successful normal confirmation:
        # no duplicate audit and no fabricated receipt.

        db.execute("BEGIN IMMEDIATE")

        normal = complete_employee_delete(
            db,
            approval_id=approval_id,
            context={
                "terminal_id": 1,
                "scanner_uid": "scanner1",
                "key_id": "key1",
                "action": "MAINTENANCE_CONFIRM",
                "accepted_at": 1150,
            },
            physical_inventory=(9,10),
        )

        check(
            normal["state"] == "completed",
            "Normal confirmation remains compatible"
        )

        recovered = invoke()

        check(
            recovered == normal,
            "Recovery recognizes normal completed deletion"
        )

        check(
            audit_count() == 1
            and receipt_count() == 0,
            "No duplicate audit or fabricated recovery receipt"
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
            "Final transaction rollback verified"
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
