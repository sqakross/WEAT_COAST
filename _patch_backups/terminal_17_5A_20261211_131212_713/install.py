import sys
import os
import sqlite3
import hashlib
import traceback
import importlib.util

from pathlib import Path
from collections import Counter

root = Path(sys.argv[1])
backup = Path(sys.argv[2])

sys.path.insert(0, str(root))
sys.dont_write_bytecode = True

def check(condition, message):
    if not condition:
        raise RuntimeError(message)
    print("PASS:", message, flush=True)

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()

protected = {
    "mobile_api/enrollment_http_v27.py":
        "8991AA9D84A74FAF5C753EEF27F7E31E194374ECEAE58FA52B5ED9158B8FD930",
    "services/terminal_attendance_http_v1.py":
        "7BD2399F259BD73B171AD322EA844C94C3281682A9ECB2A2DA8CEBF46E00BBB9",
    "services/terminal_attendance_v1.py":
        "759A540B7CFB8E0C85C0C4B5147A26ABFDE560B2F71EDC7C40FC265121DC0BAD",
    "services/terminal_storage_v1.py":
        "F9FDF6E06F8648CADD47933855BDC3F664942E405915F645A433BEB1D95804E5",
    "services/terminal_employee_delete_storage_v1.py":
        "7FAFDF722865E43668A83190DB1C9D84FF718C08DB0382D4C6FD4A666DA2E2CE",
    "services/terminal_employee_delete_attendance_v1.py":
        "55CE7F5E506C073E541FE2D0B3D5C2CD7160E38D7F86FBD80B13399C4D2C68EF",
    "services/terminal_maintenance_http_v1.py":
        "04FA65A1AD5057E343938612287F74BA3C2E23A792DBE3D179D0DE3A905C97E2",
    "migrations/versions/wccrterminal14_employee_delete_storage.py":
        "8455D278C51240CFAB0D252B91C44AF3E0E36AFE5F53608F37665C402A42B530",
}

def verify_sources():
    for relative, expected in protected.items():
        check(
            sha(root / relative) == expected,
            "Checkpoint: " + relative
        )

def revisions(db):
    return tuple(
        row[0] for row in db.execute(
            "SELECT version_num FROM alembic_version "
            "ORDER BY version_num"
        )
    )

def schema_snapshot(db):
    return tuple(db.execute("""
        SELECT type,name,tbl_name,sql
        FROM sqlite_master
        ORDER BY type,name
    """).fetchall())

def violations(db):
    return Counter(
        db.execute("PRAGMA foreign_key_check").fetchall()
    )

def integrity(db):
    return db.execute(
        "PRAGMA integrity_check"
    ).fetchall() == [("ok",)]

print("=" * 80)
print("WCCR TERMINAL - STEP 17.5A")
print("EMPLOYEE FINGERPRINT DELETE MIGRATION")
print("MODE: BACKUP + ATOMIC PRODUCTION MIGRATION")
print("=" * 80)

engine = None
committed = False

try:
    verify_sources()

    from alembic.migration import MigrationContext
    from alembic.operations import Operations
    from alembic.script import ScriptDirectory
    from alembic.config import Config

    from sqlalchemy import create_engine, event
    from sqlalchemy.engine import URL
    from sqlalchemy.pool import NullPool

    from services.terminal_employee_delete_storage_v1 import (
        TABLE,
        STATEMENTS,
    )

    check(
        TABLE == "wccr_terminal_employee_delete_v1",
        "Exact employee deletion table"
    )

    config = Config()
    config.set_main_option(
        "script_location",
        str(root / "migrations")
    )

    directory = ScriptDirectory.from_config(config)

    revision = directory.get_revision("wccrterminal14")

    check(
        revision.down_revision == "wccrterminal13",
        "Exact migration parent"
    )

    check(
        Path(revision.path).resolve() ==
        (
            root / "migrations/versions/"
            "wccrterminal14_employee_delete_storage.py"
        ).resolve(),
        "Exact migration source"
    )

    # Search only normal application database locations.
    # Never select a database from a backup or staging folder.

    candidates = set()

    locations = [
        root,
        root / "instance",
        root / "data",
        root / "database",
    ]

    for location in locations:

        if not location.is_dir():
            continue

        for path in location.iterdir():

            if (
                path.is_file()
                and path.suffix.lower()
                in (".db", ".sqlite", ".sqlite3")
            ):
                candidates.add(path.resolve())

    matches = []

    for path in sorted(candidates):

        db = None

        try:
            db = sqlite3.connect(
                path.as_uri() + "?mode=ro",
                uri=True,
                timeout=10,
            )

            current = revisions(db)

            tables = {
                row[0] for row in db.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type='table'"
                )
            }

            required = {
                "user",
                "wccr_terminals_v1",
                "wccr_terminal_fingerprint_v1",
                "wccr_terminal_maintenance_approval_v1",
                "wccr_terminal_scanner_inventory_v1",
                "employee_time_shifts",
                "employee_time_events",
            }

            if (
                "wccrterminal13" in current
                and required.issubset(tables)
                and TABLE not in tables
            ):
                matches.append(path)

        except sqlite3.Error:
            pass

        finally:
            if db is not None:
                db.close()

    check(
        len(matches) == 1,
        "Unique database matching migration prerequisites"
    )

    database = matches[0]

    print("DATABASE CANDIDATE:", database)

    # Confirm the exact database path before any production write.

    if len(sys.argv) < 4:
        print("CONFIRMATION REQUIRED")
        print("No production changes performed.")
        sys.exit(20)

    check(
        Path(sys.argv[3]).resolve() == database,
        "Operator confirmed exact production database"
    )

    backup_file = backup / "production_before_wccrterminal14.sqlite"

    check(
        not backup_file.exists(),
        "New backup destination"
    )

    # SQLite backup API includes committed WAL contents.

    with sqlite3.connect(
        database.as_uri() + "?mode=ro",
        uri=True,
        timeout=30,
    ) as source:

        with sqlite3.connect(backup_file) as destination:

            source.backup(
                destination,
                pages=256,
                sleep=0.1,
            )

            check(
                integrity(destination),
                "Backup SQLite integrity"
            )

            backup_revisions = revisions(destination)

            check(
                "wccrterminal13" in backup_revisions,
                "Backup migration checkpoint"
            )

    check(
        backup_file.stat().st_size > 0,
        "Database backup created"
    )

    print("BACKUP:", backup_file)

    # Use the actual installed Alembic migration.
    # Explicit connection and transaction avoid importing
    # or starting the production Flask application.

    engine = create_engine(
        URL.create(
            "sqlite",
            database=str(database),
        ),
        poolclass=NullPool,
    )

    @event.listens_for(engine, "connect")
    def configure(dbapi_connection, record):
        dbapi_connection.execute(
            "PRAGMA foreign_keys=ON"
        )
        dbapi_connection.execute(
            "PRAGMA recursive_triggers=ON"
        )
        dbapi_connection.execute(
            "PRAGMA busy_timeout=30000"
        )

    with engine.connect() as conn:

        try:
            conn.exec_driver_sql("BEGIN IMMEDIATE")

            raw = conn.connection.driver_connection

            check(
                raw.in_transaction,
                "Physical SQLite write transaction"
            )

            check(
                raw.execute(
                    "PRAGMA foreign_keys"
                ).fetchone() == (1,),
                "Foreign keys enabled"
            )

            check(
                raw.execute(
                    "PRAGMA recursive_triggers"
                ).fetchone() == (1,),
                "Recursive triggers enabled"
            )

            before_revisions = revisions(raw)

            check(
                before_revisions == backup_revisions,
                "Database revision unchanged since backup"
            )

            check(
                "wccrterminal13" in before_revisions
                and "wccrterminal14" not in before_revisions,
                "Production migration predecessor verified"
            )

            before_schema = schema_snapshot(raw)
            before_violations = violations(raw)

            check(
                not any(
                    row[1] == TABLE
                    for row in before_schema
                ),
                "New employee deletion table absent"
            )

            check(
                integrity(raw),
                "Pre-migration SQLite integrity"
            )

            print(
                "EXISTING FOREIGN KEY VIOLATIONS:",
                sum(before_violations.values())
            )

            verify_sources()

            context = MigrationContext.configure(
                conn,
                opts={"transactional_ddl": True},
            )

            with Operations.context(context):
                revision.module.upgrade()

            check(
                raw.in_transaction,
                "Migration retained physical transaction"
            )

            check(
                revisions(raw) == before_revisions,
                "Migration did not independently change revision"
            )

            # Advance only the verified migration branch.
            # Preserve any unrelated Alembic heads.

            updated = raw.execute("""
                UPDATE alembic_version
                SET version_num=?
                WHERE version_num=?
            """, (
                "wccrterminal14",
                "wccrterminal13",
            ))

            check(
                updated.rowcount == 1,
                "Exactly one Alembic revision advanced"
            )

            expected_revisions = tuple(sorted(
                "wccrterminal14"
                if value == "wccrterminal13"
                else value
                for value in before_revisions
            ))

            check(
                revisions(raw) == expected_revisions,
                "Exact migration revision result"
            )

            after_schema = schema_snapshot(raw)

            check(
                set(before_schema).issubset(
                    set(after_schema)
                ),
                "All existing database schema objects preserved"
            )

            additions = set(after_schema) - set(before_schema)

            check(
                len(additions) > 0,
                "New schema objects created"
            )

            check(
                all(
                    row[2] == TABLE
                    for row in additions
                ),
                "Only employee deletion schema objects added"
            )

            for kind, name, table, sql in sorted(additions):
                print("CREATED:", kind, name)

            check(
                raw.execute(
                    "SELECT COUNT(*) FROM " + TABLE
                ).fetchone() == (0,),
                "New employee deletion table empty"
            )

            check(
                violations(raw) == before_violations,
                "Existing foreign key violation set unchanged"
            )

            check(
                raw.execute(
                    "PRAGMA foreign_key_check(" + TABLE + ")"
                ).fetchall() == [],
                "New table foreign key integrity"
            )

            check(
                integrity(raw),
                "Post-migration SQLite integrity"
            )

            verify_sources()

            conn.commit()
            committed = True

            print("PRODUCTION MIGRATION COMMIT: PASS")

        except BaseException:
            if not committed:
                conn.rollback()
                print("TRANSACTION ROLLBACK: PASS")
            raise

    with sqlite3.connect(
        database.as_uri() + "?mode=ro",
        uri=True,
        timeout=30,
    ) as verify:

        check(
            revisions(verify) == expected_revisions,
            "Committed migration revision verified"
        )

        check(
            verify.execute(
                "SELECT COUNT(*) FROM " + TABLE
            ).fetchone() == (0,),
            "Committed employee deletion storage verified"
        )

    print("MIGRATION: wccrterminal13 -> wccrterminal14")
    print("PRODUCTION MIGRATION APPLIED: YES")
    print("PRODUCTION SOURCE MODIFIED: NO")
    print("EXISTING APPLICATION DATA MODIFIED: NO")
    print("ERP RESTART PERFORMED: NO")
    print("RESULT: PASS")

except SystemExit:
    raise

except BaseException as error:
    traceback.print_exc()
    print("FAIL:", repr(error))
    print("MIGRATION COMMITTED:", "YES" if committed else "NO")
    print("RESULT: FAIL")
    sys.exit(1)

finally:
    if engine is not None:
        engine.dispose()
