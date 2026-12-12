import sys
import sqlite3
import hashlib
from pathlib import Path

root = Path(sys.argv[1])
backup = Path(sys.argv[2])

target = root / "services/terminal_employee_delete_storage_v1.py"

protected = {
    "services/terminal_employee_delete_policy_v1.py":
        "02790F29378DAE0BFD2E0D7F2B3FAD829DF41E6C3F44CC3378EFC5EE7006EAD3",
    "services/terminal_employee_delete_approval_v1.py":
        "20EB03CA36573CBDC73B4AC6F5F31BE68D74E90271CA3B217DCF3AC1F0075E1D",
    "services/terminal_maintenance_approval_v1.py":
        "B80449CFBFD50250096DC085BDDDCBE5A2863BFB9E1F68645BCFB47BA08E459F",
    "services/terminal_maintenance_recovery_v1.py":
        "3F7CD4845158585CCE14019DC2F0A4A4CD71B4D896609D3045BBE6A6FDA4AE06",
    "services/terminal_maintenance_schema_v1.py":
        "4E5A972D57FDC1A1A38761E8FF421815E89C406A9CE2B96DC024BB6F65708D92",
}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()

def check(condition, message):
    if not condition:
        raise RuntimeError(message)
    print("PASS:", message)

source = '''"""Employee fingerprint deletion storage V1.

Schema only. No automatic initialization.
No scanner dispatch or production activation.
"""

import sqlite3

TABLE = "wccr_terminal_employee_delete_v1"
APPROVAL_TABLE = "wccr_terminal_maintenance_approval_v1"
BINDING_TABLE = "wccr_terminal_fingerprint_v1"

STATEMENTS = (
    """
    CREATE TABLE wccr_terminal_employee_delete_v1 (
        approval_id TEXT PRIMARY KEY NOT NULL
            REFERENCES wccr_terminal_maintenance_approval_v1(approval_id)
            ON DELETE RESTRICT,

        binding_id INTEGER NOT NULL
            REFERENCES wccr_terminal_fingerprint_v1(id)
            ON DELETE RESTRICT,

        terminal_id INTEGER NOT NULL
            REFERENCES wccr_terminals_v1(id)
            ON DELETE RESTRICT,

        user_id INTEGER NOT NULL
            REFERENCES "user"(id)
            ON DELETE RESTRICT,

        finger_slot INTEGER NOT NULL
            CHECK(finger_slot IN (1,2)),

        fingerprint_id INTEGER NOT NULL
            CHECK(fingerprint_id BETWEEN 1 AND 65534),

        binding_verified_at TEXT NOT NULL
            CHECK(length(binding_verified_at)>0),

        snapshot_request_id TEXT NOT NULL
            CHECK(length(snapshot_request_id) BETWEEN 1 AND 256),

        created_at INTEGER NOT NULL
            CHECK(created_at>0)
    )
    """,
    """
    CREATE INDEX ix_terminal_employee_delete_binding_v1
    ON wccr_terminal_employee_delete_v1(binding_id)
    """,
    """
    CREATE INDEX ix_terminal_employee_delete_user_v1
    ON wccr_terminal_employee_delete_v1(user_id,terminal_id)
    """,
    """
    CREATE TRIGGER terminal_employee_delete_insert_guard_v1
    BEFORE INSERT ON wccr_terminal_employee_delete_v1
    WHEN NOT EXISTS (
        SELECT 1
        FROM wccr_terminal_maintenance_approval_v1 a
        JOIN wccr_terminal_fingerprint_v1 f
          ON f.id=NEW.binding_id
        WHERE a.approval_id=NEW.approval_id
          AND a.terminal_id=NEW.terminal_id
          AND a.action='delete_one'
          AND a.target_id=NEW.fingerprint_id
          AND a.state='approved'
          AND a.created_at=NEW.created_at
          AND f.terminal_id=NEW.terminal_id
          AND f.user_id=NEW.user_id
          AND f.finger_slot=NEW.finger_slot
          AND f.fingerprint_id=NEW.fingerprint_id
          AND f.state='active'
          AND f.verified_at=NEW.binding_verified_at
    )
    BEGIN
        SELECT RAISE(ABORT,'Employee deletion identity mismatch');
    END
    """,
    """
    CREATE TRIGGER terminal_employee_delete_update_guard_v1
    BEFORE UPDATE ON wccr_terminal_employee_delete_v1
    BEGIN
        SELECT RAISE(ABORT,'Employee deletion identity is immutable');
    END
    """,
    """
    CREATE TRIGGER terminal_employee_delete_delete_guard_v1
    BEFORE DELETE ON wccr_terminal_employee_delete_v1
    BEGIN
        SELECT RAISE(ABORT,'Employee deletion history is permanent');
    END
    """,
)

def install_schema(db):
    if not isinstance(db, sqlite3.Connection):
        raise TypeError("SQLite connection required")

    if not db.in_transaction:
        raise RuntimeError("Active transaction required")

    if db.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
        raise RuntimeError("Foreign keys required")

    if db.execute("PRAGMA recursive_triggers").fetchone()[0] != 1:
        raise RuntimeError("Recursive triggers required")

    db.execute("SAVEPOINT employee_delete_schema_v1")

    try:
        for statement in STATEMENTS:
            db.execute(statement)

        violations = db.execute(
            "PRAGMA foreign_key_check(" + TABLE + ")"
        ).fetchall()

        if violations:
            raise RuntimeError("Employee deletion foreign key violation")

    except BaseException:
        db.execute("ROLLBACK TO employee_delete_schema_v1")
        db.execute("RELEASE employee_delete_schema_v1")
        raise

    else:
        db.execute("RELEASE employee_delete_schema_v1")
'''

installed = False

print("=" * 80)
print("WCCR TERMINAL - STEP 17.3A.3.1")
print("EMPLOYEE DELETE STORAGE SCHEMA")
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

    namespace = {}
    exec(compile(source, str(target), "exec"), namespace)

    check(True, "Candidate Python syntax")

    db = sqlite3.connect(":memory:")

    try:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA recursive_triggers=ON")

        # Minimal isolated parent schema.
        # No production database connection.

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

            CREATE TABLE wccr_terminal_maintenance_approval_v1 (
                approval_id TEXT PRIMARY KEY,
                terminal_id INTEGER NOT NULL,
                action TEXT NOT NULL,
                target_id INTEGER,
                state TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );

            INSERT INTO "user" VALUES (10),(20);
            INSERT INTO wccr_terminals_v1 VALUES (1),(2);

            INSERT INTO wccr_terminal_fingerprint_v1
            VALUES
                (100,1,10,1,8,'active','2026-12-11'),
                (101,1,10,2,9,'active','2026-12-11'),
                (102,1,20,1,10,'active','2026-12-11');

            INSERT INTO wccr_terminal_maintenance_approval_v1
            VALUES
                ('approval1',1,'delete_one',8,'approved',1000),
                ('approval2',1,'delete_one',9,'approved',1000),
                ('approval3',1,'delete_all',NULL,'approved',1000),
                ('approval4',1,'delete_one',8,'completed',1000);
        """)

        install = namespace["install_schema"]

        try:
            install(db)
        except RuntimeError:
            check(True, "Missing transaction rejected")
        else:
            raise RuntimeError("Missing transaction accepted")

        db.execute("BEGIN IMMEDIATE")

        install(db)

        check(
            db.execute("""
                SELECT COUNT(*)
                FROM sqlite_master
                WHERE name='wccr_terminal_employee_delete_v1'
            """).fetchone()[0] == 1,
            "Storage schema created"
        )

        sql = """
            INSERT INTO wccr_terminal_employee_delete_v1
            (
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
        """

        valid = (
            "approval1",100,1,10,1,8,
            "2026-12-11","snapshot1",1000
        )

        def rejected(statement, parameters, message):
            try:
                db.execute(statement, parameters)
            except sqlite3.IntegrityError:
                check(True, message)
            else:
                raise RuntimeError(
                    "Unexpected acceptance: " + message
                )

        def changed(index, value):
            row = list(valid)
            row[index] = value
            return tuple(row)

        rejected(sql, changed(3,20), "Wrong employee rejected")
        rejected(sql, changed(2,2), "Wrong terminal rejected")
        rejected(sql, changed(4,2), "Wrong finger slot rejected")
        rejected(sql, changed(5,9), "Wrong fingerprint rejected")
        rejected(sql, changed(1,101), "Wrong binding rejected")
        rejected(sql, changed(6,"invalid"), "Changed verification rejected")
        rejected(sql, changed(8,1001), "Changed creation time rejected")
        rejected(sql, changed(0,"approval3"), "Clear All rejected")
        rejected(sql, changed(0,"approval4"), "Completed approval rejected")
        rejected(sql, changed(0,"missing"), "Missing approval rejected")

        db.execute("""
            UPDATE wccr_terminal_fingerprint_v1
            SET state='recovery_required'
            WHERE id=100
        """)

        rejected(sql, valid, "Non-active binding rejected")

        db.execute("""
            UPDATE wccr_terminal_fingerprint_v1
            SET state='active'
            WHERE id=100
        """)

        db.execute(sql, valid)

        check(
            db.execute("""
                SELECT binding_id,user_id,finger_slot,fingerprint_id
                FROM wccr_terminal_employee_delete_v1
            """).fetchone() == (100,10,1,8),
            "Exact employee binding stored"
        )

        rejected(sql, valid, "Duplicate approval rejected")

        rejected("""
            UPDATE wccr_terminal_employee_delete_v1
            SET user_id=20
        """, (), "Stored identity immutable")

        rejected("""
            DELETE FROM wccr_terminal_employee_delete_v1
        """, (), "Deletion history protected")

        check(
            db.execute("""
                SELECT COUNT(*)
                FROM wccr_terminal_fingerprint_v1
                WHERE state='active'
            """).fetchone()[0] == 3,
            "All employee fingerprints preserved"
        )

        check(
            db.execute("PRAGMA foreign_key_check").fetchall() == [],
            "Foreign key integrity"
        )

        db.rollback()

        check(
            db.execute("""
                SELECT COUNT(*)
                FROM sqlite_master
                WHERE name='wccr_terminal_employee_delete_v1'
            """).fetchone()[0] == 0,
            "Schema rollback verified"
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
