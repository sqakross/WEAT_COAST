import sys
import ast
import sqlite3
import hashlib
import os
from pathlib import Path

root = Path(sys.argv[1])
backup = Path(sys.argv[2])

sys.path.insert(0, str(root))
sys.dont_write_bytecode = True

target = root / "services/terminal_storage_v1.py"

expected = (
    "E3A5FA141BC6C2220D9D7602141EB6DAEAADFC0FCF85629EAA9941613A0C95F7"
)

protected = {
    "services/terminal_employee_delete_attendance_v1.py":
        "55CE7F5E506C073E541FE2D0B3D5C2CD7160E38D7F86FBD80B13399C4D2C68EF",
    "services/terminal_employee_delete_router_v1.py":
        "32A4835147D70C1696B59F7BE452BB6F5D0B212A674C0EF9CEDD8D12FE0BBEF3",
    "services/terminal_maintenance_http_v1.py":
        "04FA65A1AD5057E343938612287F74BA3C2E23A792DBE3D179D0DE3A905C97E2",
    "services/terminal_employee_delete_storage_v1.py":
        "7FAFDF722865E43668A83190DB1C9D84FF718C08DB0382D4C6FD4A666DA2E2CE",
    "services/terminal_maintenance_approval_v1.py":
        "B80449CFBFD50250096DC085BDDDCBE5A2863BFB9E1F68645BCFB47BA08E459F",
    "services/terminal_transaction_v1.py":
        "8866ACE2683CEC80ABB5BEB2483F816104DCA6DEFE430C03CE7EAE664913EB0A",
    "services/terminal_session_http_v1.py":
        "50C8264BC33100CF905FCDD3D033947E13345F649534ADA8CF5C04B6B1C98CE4",
    "mobile_api/enrollment_http_v27.py":
        "01FC46F6A970225CEBE852A8B30E4E6D40AE80184E9599ACD1B47832E6BE328A",
    "migrations/versions/wccrterminal14_employee_delete_storage.py":
        "8455D278C51240CFAB0D252B91C44AF3E0E36AFE5F53608F37665C402A42B530",
}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()

def check(condition, message):
    if not condition:
        raise RuntimeError(message)
    print("PASS:", message)

def atomic_write(path, payload):
    temporary = path.with_name(
        path.name + ".wccr_173b4.tmp"
    )

    with temporary.open("xb") as output:
        output.write(payload)
        output.flush()
        os.fsync(output.fileno())

    try:
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()

installed = False
original = None

print("=" * 80)
print("WCCR TERMINAL - STEP 17.3B.4 FIX2")
print("BIOMETRIC IDENTITY MAINTENANCE GUARD")
print("MODE: SOURCE PATCH + ISOLATED SQLITE TEST")
print("PRODUCTION DATABASE MODIFIED: NO")
print("=" * 80)

try:
    check(
        sha(target) == expected,
        "Original fingerprint storage checkpoint"
    )

    for relative, digest in protected.items():
        check(
            sha(root / relative) == digest,
            "Checkpoint: " + relative
        )

    original = target.read_bytes()
    text = original.decode("utf-8-sig")
    newline = "\r\n" if "\r\n" in text else "\n"

    marker = "WCCR_EMPLOYEE_DELETE_LOOKUP_GUARD_V1"

    check(
        marker not in text,
        "Patch not previously installed"
    )

    tree = ast.parse(text)

    functions = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "resolve_fingerprint"
    ]

    check(
        len(functions) == 1,
        "Unique fingerprint resolver"
    )

    function = functions[0]

    old_sql = (
        "          AND u.employee_time_tracking_enabled = 1"
    )

    new_sql = newline.join((
        old_sql,
        "          -- " + marker,
        "          AND NOT EXISTS (",
        "              SELECT 1",
        "              FROM wccr_terminal_employee_delete_v1 AS ed",
        "              JOIN wccr_terminal_maintenance_approval_v1 AS ma",
        "                ON ma.approval_id = ed.approval_id",
        "              WHERE ed.user_id = f.user_id",
        "                AND ma.state IN (",
        "                    'approved',",
        "                    'dispatched',",
        "                    'recovery_required'",
        "                )",
        "          )",
    ))

    function_text = ast.get_source_segment(
        text, function
    )

    check(
        function_text.count(old_sql) == 1
        and text.count(old_sql) == 1,
        "Unique existing fingerprint admission condition"
    )

    candidate = text.replace(old_sql, new_sql, 1)

    check(
        candidate.replace(new_sql, old_sql, 1) == text,
        "Only fingerprint lookup predicate changed"
    )

    compile(candidate, str(target), "exec")

    check(True, "Candidate Python syntax")

    namespace = {}

    exec(
        compile(candidate, str(target), "exec"),
        namespace
    )

    resolve = namespace["resolve_fingerprint"]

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

    from services.terminal_employee_delete_attendance_v1 import (
        employee_delete_block,
    )

    db = sqlite3.connect(":memory:")

    try:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA recursive_triggers=ON")

        db.executescript("""
            CREATE TABLE "user" (
                id INTEGER PRIMARY KEY,
                employee_time_tracking_enabled INTEGER
            );

            CREATE TABLE wccr_terminals_v1 (
                id INTEGER PRIMARY KEY,
                terminal_uid TEXT,
                enabled INTEGER
            );

            CREATE TABLE wccr_terminal_employee_policy_v1 (
                user_id INTEGER PRIMARY KEY,
                enabled INTEGER
            );

            CREATE TABLE wccr_terminal_fingerprint_v1 (
                id INTEGER PRIMARY KEY,
                terminal_id INTEGER,
                user_id INTEGER,
                finger_slot INTEGER,
                fingerprint_id INTEGER,
                state TEXT,
                verified_at TEXT
            );

            INSERT INTO "user"
            VALUES (1,1),(10,1),(20,1),(30,1);

            INSERT INTO wccr_terminals_v1
            VALUES
                (1,'terminal1',1),
                (2,'terminal2',1);

            INSERT INTO wccr_terminal_employee_policy_v1
            VALUES (10,1),(20,1),(30,1);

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

        check(
            True,
            "Actual employee deletion storage initialized"
        )

        def fingerprints():
            return db.execute("""
                SELECT *
                FROM wccr_terminal_fingerprint_v1
                ORDER BY id
            """).fetchall()

        original_bindings = fingerprints()

        def lookup(terminal, fid, expected_user, message):
            actual = resolve(db, terminal, fid)

            check(
                actual == expected_user,
                message + " result=" + repr(actual)
            )

        def normal():
            lookup("terminal1",8,10,"First finger allowed")
            lookup("terminal2",9,10,"Second finger allowed")
            lookup("terminal1",10,20,"Other employee allowed")
            lookup("terminal2",11,30,"Other terminal allowed")

        normal()

        lookup("unknown",8,None,"Unknown terminal rejected")
        lookup("terminal1",999,None,"Unknown fingerprint rejected")
        lookup("terminal1",True,None,"Boolean fingerprint rejected")
        lookup("terminal1","8",None,"String fingerprint rejected")
        lookup("terminal1",0,None,"Invalid fingerprint rejected")

        # Preserve every existing admission condition.

        for statement, terminal, fid, message in (
            (
                "UPDATE wccr_terminals_v1 SET enabled=0 WHERE id=1",
                "terminal1",8,
                "Disabled terminal rejected",
            ),
            (
                "UPDATE wccr_terminal_employee_policy_v1 "
                "SET enabled=0 WHERE user_id=10",
                "terminal1",8,
                "Disabled employee policy rejected",
            ),
            (
                'UPDATE "user" SET employee_time_tracking_enabled=0 '
                "WHERE id=10",
                "terminal1",8,
                "Disabled time tracking rejected",
            ),
            (
                "UPDATE wccr_terminal_fingerprint_v1 "
                "SET state='revoked' WHERE id=100",
                "terminal1",8,
                "Revoked fingerprint rejected",
            ),
            (
                "UPDATE wccr_terminal_fingerprint_v1 "
                "SET state='pending' WHERE id=100",
                "terminal1",8,
                "Pending fingerprint rejected",
            ),
            (
                "UPDATE wccr_terminal_fingerprint_v1 "
                "SET verified_at=NULL WHERE id=100",
                "terminal1",8,
                "Unverified fingerprint rejected",
            ),
        ):
            db.execute("BEGIN IMMEDIATE")
            db.execute(statement)
            lookup(terminal,fid,None,message)
            db.rollback()

        approval_id = "a" * 64

        def add_approval(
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
                    "Employee deletion test",
                    1000,
                    1300,
                )
            )

        def add_employee_operation():
            add_approval(
                approval_id,1,8,(8,10),(10,)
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
                    "verified1","snapshot1",1000
                )
            )

        def blocked(state):

            lookup(
                "terminal1",8,None,
                state + ": target finger blocked"
            )

            lookup(
                "terminal2",9,None,
                state + ": second finger blocked across terminals"
            )

            lookup(
                "terminal1",10,20,
                state + ": unrelated employee unaffected"
            )

            lookup(
                "terminal2",11,30,
                state + ": unrelated terminal unaffected"
            )

            result = employee_delete_block(
                db,user_id=10
            )

            check(
                result is not None
                and result["state"] == state,
                "Lookup agrees with employee attendance guard"
            )

        db.execute("BEGIN IMMEDIATE")
        add_employee_operation()

        blocked("approved")

        db.execute(
            f"""
            UPDATE {APPROVAL_TABLE}
            SET state='dispatched',
                dispatched_at=1100
            WHERE approval_id=?
            """,
            (approval_id,)
        )

        blocked("dispatched")

        db.execute(
            f"""
            UPDATE {APPROVAL_TABLE}
            SET state='recovery_required'
            WHERE approval_id=?
            """,
            (approval_id,)
        )

        blocked("recovery_required")

        check(
            fingerprints() == original_bindings,
            "Pending deletion never changes fingerprint bindings"
        )

        db.rollback()

        # Expired approval restores normal identification.

        db.execute("BEGIN IMMEDIATE")
        add_employee_operation()

        db.execute(
            f"""
            UPDATE {APPROVAL_TABLE}
            SET state='expired'
            WHERE approval_id=?
            """,
            (approval_id,)
        )

        normal()

        check(
            employee_delete_block(db,user_id=10) is None,
            "Expired approval releases guard"
        )

        db.rollback()

        # Completed deletion: only remaining active
        # fingerprint may resolve.

        db.execute("BEGIN IMMEDIATE")
        add_employee_operation()

        db.execute(
            f"""
            UPDATE {APPROVAL_TABLE}
            SET state='dispatched',
                dispatched_at=1100
            WHERE approval_id=?
            """,
            (approval_id,)
        )

        db.execute("""
            UPDATE wccr_terminal_fingerprint_v1
            SET state='revoked'
            WHERE id=100
        """)

        db.execute(
            f"""
            UPDATE {APPROVAL_TABLE}
            SET state='completed',
                completed_at=1200
            WHERE approval_id=?
            """,
            (approval_id,)
        )

        lookup(
            "terminal1",8,None,
            "Completed deletion: removed finger rejected"
        )

        lookup(
            "terminal2",9,10,
            "Completed deletion: remaining finger allowed"
        )

        check(
            employee_delete_block(db,user_id=10) is None,
            "Completed approval releases employee guard"
        )

        db.rollback()

        # Existing technical maintenance remains separate.

        db.execute("BEGIN IMMEDIATE")

        add_approval(
            "b" * 64,1,99,(8,10,99),(8,10)
        )

        normal()

        check(
            employee_delete_block(db,user_id=10) is None,
            "Technical maintenance creates no employee-specific block"
        )

        db.rollback()

        # Missing migration must fail closed.

        db.execute("BEGIN IMMEDIATE")
        db.execute(f"DROP TABLE {EMPLOYEE_TABLE}")

        try:
            resolve(db,"terminal1",8)
        except sqlite3.OperationalError:
            check(
                True,
                "Missing migration cannot bypass fingerprint guard"
            )
        else:
            raise RuntimeError(
                "Missing schema incorrectly allowed lookup"
            )

        db.rollback()

        check(
            fingerprints() == original_bindings,
            "All original fingerprint bindings preserved"
        )

        check(
            db.execute(
                f"SELECT COUNT(*) FROM {APPROVAL_TABLE}"
            ).fetchone()[0] == 0,
            "All test approvals rolled back"
        )

        check(
            db.execute(
                "PRAGMA foreign_key_check"
            ).fetchall() == [],
            "Foreign key integrity"
        )

    finally:
        db.close()

    payload = candidate.encode("utf-8")

    if original.startswith(b"\xef\xbb\xbf"):
        payload = b"\xef\xbb\xbf" + payload

    original_backup = backup / target.name
    original_backup.write_bytes(original)

    check(
        sha(original_backup) == expected,
        "Original storage backup verified"
    )

    staged = backup / ("candidate_" + target.name)
    staged.write_bytes(payload)

    check(
        staged.read_bytes() == payload,
        "Staged candidate verified"
    )

    for relative, digest in protected.items():
        check(
            sha(root / relative) == digest,
            "Protected source unchanged: " + relative
        )

    check(
        target.read_bytes() == original,
        "Production source unchanged before installation"
    )

    atomic_write(target,payload)
    installed = True

    check(
        target.read_bytes() == payload,
        "Installed source verified"
    )

    compile(target.read_bytes(),str(target),"exec")

    check(True,"Installed Python syntax")

    print("BACKUP:",original_backup)
    print("SHA256 BEFORE:",expected)
    print("SHA256 AFTER:",sha(target))
    print("FINGERPRINT LOOKUP GUARD INTEGRATED: YES")
    print("ATTENDANCE TRANSACTION VERIFIED: NO")
    print("PRODUCTION MIGRATION APPLIED: NO")
    print("PRODUCTION DATABASE MODIFIED: NO")
    print("ERP RESTART PERFORMED: NO")
    print("RESULT: PASS")

except BaseException as error:

    if installed and original is not None:
        atomic_write(target,original)

        if sha(target) == expected:
            print("ROLLBACK: Original storage restored")
        else:
            print("CRITICAL: Rollback verification failed")

    print("FAIL:",repr(error))
    print("RESULT: FAIL")
    sys.exit(1)
