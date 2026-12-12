import sys
import sqlite3
import hashlib
from pathlib import Path

root = Path(sys.argv[1])
backup = Path(sys.argv[2])

sys.path.insert(0, str(root))
sys.dont_write_bytecode = True

target = root / "services/terminal_employee_delete_router_v1.py"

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
    "services/terminal_employee_delete_attendance_v1.py":
        "55CE7F5E506C073E541FE2D0B3D5C2CD7160E38D7F86FBD80B13399C4D2C68EF",
    "services/terminal_maintenance_http_v1.py":
        "0C3D75D75227136B2EB246FA644E9AA5BD45BDD11E83F52599430A15FCDF3AE8",
    "services/terminal_maintenance_approval_v1.py":
        "B80449CFBFD50250096DC085BDDDCBE5A2863BFB9E1F68645BCFB47BA08E459F",
    "services/terminal_maintenance_recovery_v1.py":
        "3F7CD4845158585CCE14019DC2F0A4A4CD71B4D896609D3045BBE6A6FDA4AE06",
    "migrations/versions/wccrterminal14_employee_delete_storage.py":
        "8455D278C51240CFAB0D252B91C44AF3E0E36AFE5F53608F37665C402A42B530",
}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()

def check(condition, message):
    if not condition:
        raise RuntimeError(message)
    print("PASS:", message)

source = '''"""Unified maintenance operation routing.

Employee-specific operations are identified exclusively
by their immutable database sidecar.

No client-controlled operation type is accepted.
Existing signed HTTP admission remains mandatory.
"""

from services.terminal_employee_delete_storage_v1 import (
    TABLE as EMPLOYEE_TABLE,
)

from services.terminal_maintenance_approval_v1 import (
    transaction,
    load,
    dispatch as technical_dispatch,
    complete as technical_complete,
)

from services.terminal_maintenance_recovery_v1 import (
    reconcile as technical_reconcile,
)

from services.terminal_employee_delete_dispatch_v1 import (
    dispatch_employee_delete,
)

from services.terminal_employee_delete_confirmation_v1 import (
    complete_employee_delete,
)

from services.terminal_employee_delete_recovery_v1 import (
    reconcile_employee_delete,
)

from services.terminal_maintenance_policy_v1 import (
    require,
)


def is_employee_operation(db, *, approval_id):
    transaction(db)

    require(
        db.execute(
            "PRAGMA recursive_triggers"
        ).fetchone()[0] == 1,
        "Recursive triggers required"
    )

    approval = load(db, approval_id)

    row = db.execute(
        f"""
        SELECT terminal_id,fingerprint_id,created_at
        FROM {EMPLOYEE_TABLE}
        WHERE approval_id=?
        """,
        (approval_id,)
    ).fetchone()

    if row is None:
        return False

    require(
        approval["action"] == "delete_one"
        and tuple(row) == (
            approval["terminal_id"],
            approval["target_id"],
            approval["created_at"],
        ),
        "Employee maintenance routing identity mismatch"
    )

    return True


def dispatch(
    db, *,
    approval_id,
    context,
    physical_inventory,
    authorize,
):
    handler = (
        dispatch_employee_delete
        if is_employee_operation(
            db, approval_id=approval_id
        )
        else technical_dispatch
    )

    return handler(
        db,
        approval_id=approval_id,
        context=context,
        physical_inventory=physical_inventory,
        authorize=authorize,
    )


def complete(
    db, *,
    approval_id,
    context,
    physical_inventory,
):
    handler = (
        complete_employee_delete
        if is_employee_operation(
            db, approval_id=approval_id
        )
        else technical_complete
    )

    return handler(
        db,
        approval_id=approval_id,
        context=context,
        physical_inventory=physical_inventory,
    )


def reconcile(
    db, *,
    approval_id,
    context,
    physical_inventory,
):
    handler = (
        reconcile_employee_delete
        if is_employee_operation(
            db, approval_id=approval_id
        )
        else technical_reconcile
    )

    return handler(
        db,
        approval_id=approval_id,
        context=context,
        physical_inventory=physical_inventory,
    )
'''

installed = False

print("=" * 80)
print("WCCR TERMINAL - STEP 17.3B.2")
print("UNIFIED MAINTENANCE API ROUTING")
print("MODE: SOURCE INSTALL + ISOLATED ROUTING TEST")
print("PRODUCTION DATABASE MODIFIED: NO")
print("LIVE HTTP INTEGRATION: NO")
print("=" * 80)

try:
    check(not target.exists(), "New router target absent")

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

    check(True, "Candidate syntax and real service imports")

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
            INSERT INTO wccr_terminals_v1 VALUES (1),(2),(3);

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

        employee_id = "a" * 64
        technical_id = "b" * 64
        clear_all_id = "c" * 64

        def add_approval(
            approval_id,
            terminal_id,
            action,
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
                    action,
                    target_id,
                    encode(before),
                    encode(after),
                    "Test maintenance operation",
                    1000,
                    1300,
                )
            )

        add_approval(
            employee_id,1,"delete_one",8,
            (8,9,10),(9,10)
        )

        add_approval(
            technical_id,2,"delete_one",99,
            (99,100),(100,)
        )

        add_approval(
            clear_all_id,3,"delete_all",None,
            (50,51),()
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
                employee_id,100,1,10,1,8,
                "verified1","snapshot1",1000
            )
        )

        db.commit()

        check(True, "Actual maintenance storage initialized")

        original_approvals = db.execute(
            f"SELECT * FROM {APPROVAL_TABLE} ORDER BY approval_id"
        ).fetchall()

        original_bindings = db.execute("""
            SELECT *
            FROM wccr_terminal_fingerprint_v1
            ORDER BY id
        """).fetchall()

        calls = []

        def handler(name):
            def invoke(connection, **kwargs):
                calls.append((name,connection,kwargs))
                return {"handler": name}
            return invoke

        handler_names = (
            "technical_dispatch",
            "technical_complete",
            "technical_reconcile",
            "dispatch_employee_delete",
            "complete_employee_delete",
            "reconcile_employee_delete",
        )

        for name in handler_names:
            namespace[name] = handler(name)

        classify = namespace["is_employee_operation"]

        db.execute("BEGIN IMMEDIATE")

        check(
            classify(db,approval_id=employee_id) is True,
            "Employee operation identified by immutable sidecar"
        )

        check(
            classify(db,approval_id=technical_id) is False,
            "Technical Delete One identified"
        )

        check(
            classify(db,approval_id=clear_all_id) is False,
            "Technical Clear All identified"
        )

        authorize = lambda *args: True

        routes = (
            (
                "dispatch",
                "dispatch_employee_delete",
                "technical_dispatch",
                "MAINTENANCE_DISPATCH",
            ),
            (
                "complete",
                "complete_employee_delete",
                "technical_complete",
                "MAINTENANCE_CONFIRM",
            ),
            (
                "reconcile",
                "reconcile_employee_delete",
                "technical_reconcile",
                "MAINTENANCE_RECONCILE",
            ),
        )

        for route, employee_handler, technical_handler, action in routes:

            for approval_id, terminal_id, expected in (
                (employee_id,1,employee_handler),
                (technical_id,2,technical_handler),
                (clear_all_id,3,technical_handler),
            ):

                context = {
                    "terminal_id": terminal_id,
                    "scanner_uid": "scanner" + str(terminal_id),
                    "key_id": "key" + str(terminal_id),
                    "action": action,
                    "accepted_at": 1100,
                    "issued_at": 1099,
                }

                arguments = {
                    "approval_id": approval_id,
                    "context": context,
                    "physical_inventory": (8,9,10),
                }

                if route == "dispatch":
                    arguments["authorize"] = authorize

                count_before = len(calls)

                result = namespace[route](
                    db, **arguments
                )

                check(
                    result == {"handler": expected},
                    route + " routes to " + expected
                )

                check(
                    len(calls) == count_before + 1,
                    "Exactly one handler invoked"
                )

                name, connection, forwarded = calls[-1]

                check(
                    connection is db
                    and forwarded == arguments
                    and forwarded["context"] is context,
                    "Original transaction and signed context preserved"
                )

        check(
            len(calls) == 9,
            "All nine operation routing cases verified"
        )

        def reject(operation, message):
            count_before = len(calls)

            try:
                operation()
            except (ValueError,RuntimeError,sqlite3.Error):
                check(True, message)
            else:
                raise RuntimeError(
                    "Unexpected acceptance: " + message
                )

            check(
                len(calls) == count_before,
                "No handler invoked after rejection"
            )

        reject(
            lambda: namespace["complete"](
                db,
                approval_id="d" * 64,
                context={},
                physical_inventory=(),
            ),
            "Unknown approval rejected"
        )

        reject(
            lambda: namespace["complete"](
                db,
                approval_id="invalid",
                context={},
                physical_inventory=(),
            ),
            "Invalid approval identifier rejected"
        )

        # Simulate corrupted approval identity.
        # Router must fail closed instead of falling
        # back to the technical handler.

        db.execute("SAVEPOINT corrupt_identity")

        db.execute(
            f"""
            UPDATE {APPROVAL_TABLE}
            SET target_id=9
            WHERE approval_id=?
            """,
            (employee_id,)
        )

        reject(
            lambda: namespace["complete"](
                db,
                approval_id=employee_id,
                context={},
                physical_inventory=(),
            ),
            "Corrupted employee routing identity rejected"
        )

        db.execute("ROLLBACK TO corrupt_identity")
        db.execute("RELEASE corrupt_identity")

        # Missing sidecar schema must not fall back
        # to legacy technical operations.

        db.execute("SAVEPOINT missing_schema")

        db.execute(
            f"DROP TABLE {EMPLOYEE_TABLE}"
        )

        reject(
            lambda: namespace["complete"](
                db,
                approval_id=employee_id,
                context={},
                physical_inventory=(),
            ),
            "Missing employee schema fails closed"
        )

        db.execute("ROLLBACK TO missing_schema")
        db.execute("RELEASE missing_schema")

        check(
            db.execute(
                f"SELECT * FROM {APPROVAL_TABLE} ORDER BY approval_id"
            ).fetchall() == original_approvals,
            "Router does not modify approval records"
        )

        check(
            db.execute("""
                SELECT *
                FROM wccr_terminal_fingerprint_v1
                ORDER BY id
            """).fetchall() == original_bindings,
            "Router does not modify fingerprint bindings"
        )

        check(
            db.execute(
                "PRAGMA foreign_key_check"
            ).fetchall() == [],
            "Foreign key integrity"
        )

        db.rollback()

        reject(
            lambda: classify(
                db,approval_id=employee_id
            ),
            "Missing transaction rejected"
        )

        # Verify a selected handler's error is propagated
        # without retry or fallback to another handler.

        db.execute("BEGIN IMMEDIATE")

        def failing_handler(connection, **kwargs):
            raise ValueError("Injected employee handler failure")

        namespace["complete_employee_delete"] = failing_handler

        reject(
            lambda: namespace["complete"](
                db,
                approval_id=employee_id,
                context={},
                physical_inventory=(9,10),
            ),
            "Employee handler failure cannot fall back to technical handler"
        )

        db.rollback()

    finally:
        db.close()

    payload = source.encode("utf-8")

    staged = backup / target.name
    staged.write_bytes(payload)

    check(
        staged.read_bytes() == payload,
        "Staged router verified"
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
        "Installed router verified"
    )

    compile(target.read_bytes(),str(target),"exec")

    check(True, "Installed Python syntax")

    print("INSTALLED:", target)
    print("SHA256:", sha(target))
    print("PRODUCTION DATABASE MODIFIED: NO")
    print("PRODUCTION MIGRATION APPLIED: NO")
    print("LIVE HTTP INTEGRATION: NO")
    print("LIVE DISPATCH ENABLED: NO")
    print("ERP RESTART REQUIRED: NO")
    print("RESULT: PASS")

except BaseException as error:

    if installed and target.exists():
        target.unlink()
        print("ROLLBACK: New router removed")

    print("FAIL:", repr(error))
    print("RESULT: FAIL")
    sys.exit(1)
