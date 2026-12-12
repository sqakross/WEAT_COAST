import ast
import hashlib
import importlib.util
import pathlib
import sqlite3
import sys

from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory

from sqlalchemy import create_engine

root = pathlib.Path(sys.argv[1]).resolve()
database = pathlib.Path(sys.argv[2]).resolve()
work = pathlib.Path(sys.argv[3]).resolve()
migration = pathlib.Path(sys.argv[4]).resolve()

sys.path.insert(0,str(root))

from services.terminal_maintenance_schema_v1 import (
    STATEMENTS as BASE_STATEMENTS,
)

from services.terminal_maintenance_recovery_v1 import (
    STATEMENTS as RECOVERY_STATEMENTS,
)

OLD = "wccrterminal11"
NEW = "wccrterminal12"

checks = 0


def ok(condition,name):
    global checks

    if not condition:
        raise AssertionError(name)

    checks += 1
    print("PASS:",name,flush=True)


def schema(db):
    return {
        (kind,name):(table,sql)
        for kind,name,table,sql
        in db.execute("""
            SELECT type,name,tbl_name,sql
            FROM sqlite_master
            ORDER BY type,name
        """)
    }


def quote(name):
    return '"' + name.replace('"','""') + '"'


def snapshot(db,tables):
    result = {}

    for table in tables:

        digest = hashlib.sha256()
        count = 0

        for row in db.execute(
            "SELECT * FROM "+quote(table)
        ):

            raw = repr(tuple(row)).encode(
                "utf-8",
                errors="backslashreplace"
            )

            digest.update(
                len(raw).to_bytes(8,"big")
            )

            digest.update(raw)
            count += 1

        result[table] = (
            count,
            digest.hexdigest()
        )

    return result


def foreign_violations(db):
    return sorted(
        repr(tuple(row))
        for row in db.execute(
            "PRAGMA foreign_key_check"
        )
    )


def integrity(db):
    return db.execute(
        "PRAGMA integrity_check"
    ).fetchall() == [("ok",)]


def revision(db):
    return db.execute("""
        SELECT version_num
        FROM alembic_version
    """).fetchall()


def verify_migrated(db,old_schema,old_data,fk):
    current = schema(db)

    ok(
        all(
            current.get(key)==value
            for key,value in old_schema.items()
        ),
        "Original database objects preserved"
    )

    ok(
        snapshot(db,old_data.keys())==old_data,
        "Original table data preserved"
    )

    added = set(current)-set(old_schema)

    ok(
        sum(
            kind=="table"
            for kind,name in added
        )==2,
        "Two maintenance tables created"
    )

    ok(
        sum(
            kind=="trigger"
            for kind,name in added
        )==12,
        "Twelve protection triggers created"
    )

    for name in (
        "wccr_terminal_maintenance_approval_v1",
        "wccr_terminal_maintenance_recovery_receipt_v1",
    ):

        ok(
            db.execute(
                "SELECT COUNT(*) FROM "+quote(name)
            ).fetchone()[0]==0,
            name+" initially empty"
        )

    ok(
        foreign_violations(db)==fk,
        "No new foreign key violations"
    )

    ok(
        integrity(db),
        "Database integrity verified"
    )


def load_migration():

    spec = importlib.util.spec_from_file_location(
        "wccrterminal12_candidate",
        migration
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def run_upgrade(db):

    # Execute the actual migration upgrade using
    # an operation adapter on the caller-owned
    # SQLite transaction.

    module = load_migration()

    class SQLiteOperations:

        def execute(self,statement):
            db.execute(statement)

    module.op = SQLiteOperations()
    module.upgrade()


ast.parse(
    migration.read_text(encoding="utf-8")
)

ok(True,"Migration Python syntax")

scripts = ScriptDirectory(
    str(root/"migrations")
)

ok(
    scripts.get_heads()==[NEW],
    "Unique Alembic migration head"
)

ok(
    scripts.get_revision(NEW).down_revision==OLD,
    "Migration revision chain verified"
)

backup = work/"inventory_before_wccrterminal12.db"
trial = work/"inventory_migration_trial.db"

ok(
    not backup.exists()
    and not trial.exists(),
    "Backup destinations are new"
)

db = sqlite3.connect(
    str(database),
    timeout=30,
    isolation_level=None
)

committed = False

try:

    db.execute("PRAGMA busy_timeout=30000")
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA recursive_triggers=ON")

    ok(
        db.execute(
            "PRAGMA foreign_keys"
        ).fetchone()[0]==1,
        "Foreign key enforcement enabled"
    )

    db.execute("BEGIN IMMEDIATE")

    ok(
        db.in_transaction,
        "Exclusive writer reservation acquired"
    )

    ok(
        revision(db)==[(OLD,)],
        "Production revision verified"
    )

    ok(
        integrity(db),
        "Production database integrity before migration"
    )

    old_schema = schema(db)

    tables = [
        name
        for kind,name in old_schema
        if kind=="table"
        and name!="alembic_version"
    ]

    old_data = snapshot(db,tables)
    fk = foreign_violations(db)

    print(
        "BASELINE FOREIGN KEY VIOLATIONS:",
        len(fk),
        flush=True
    )

    for name in (
        "wccr_terminal_maintenance_approval_v1",
        "wccr_terminal_maintenance_recovery_receipt_v1",
    ):

        ok(
            ("table",name) not in old_schema,
            name+" absent before migration"
        )

    # Separate read-only connection can back up
    # the committed state while the main connection
    # prevents concurrent writers.

    reader = sqlite3.connect(
        database.as_uri()+"?mode=ro",
        uri=True,
        timeout=30
    )

    destination = sqlite3.connect(str(backup))

    try:
        reader.backup(destination)
    finally:
        destination.close()
        reader.close()

    saved = sqlite3.connect(
        backup.as_uri()+"?mode=ro",
        uri=True
    )

    try:

        ok(
            integrity(saved),
            "Production backup integrity"
        )

        ok(
            revision(saved)==[(OLD,)],
            "Backup revision verified"
        )

        ok(
            schema(saved)==old_schema,
            "Backup schema matches production"
        )

        ok(
            snapshot(saved,tables)==old_data,
            "Backup data matches production"
        )

        trial_db = sqlite3.connect(
            str(trial),
            isolation_level=None
        )

        try:
            saved.backup(trial_db)
        except Exception:
            trial_db.close()
            raise

    finally:
        saved.close()

    try:

        trial_db.execute(
            "PRAGMA foreign_keys=ON"
        )

        trial_db.execute(
            "PRAGMA recursive_triggers=ON"
        )

        trial_db.execute("BEGIN IMMEDIATE")

        run_upgrade(trial_db)

        verify_migrated(
            trial_db,
            old_schema,
            old_data,
            fk
        )

        trial_db.rollback()

        ok(
            schema(trial_db)==old_schema,
            "Actual migration rollback verified"
        )

        ok(
            snapshot(trial_db,tables)==old_data,
            "Trial rollback preserves original data"
        )

    finally:
        trial_db.close()

    # Production installation begins only after
    # successful backup and actual migration trial.

    run_upgrade(db)

    verify_migrated(
        db,
        old_schema,
        old_data,
        fk
    )

    changed = db.execute("""
        UPDATE alembic_version
        SET version_num=?
        WHERE version_num=?
    """,(NEW,OLD))

    ok(
        changed.rowcount==1,
        "Exactly one Alembic revision updated"
    )

    ok(
        revision(db)==[(NEW,)],
        "New production revision verified"
    )

    db.commit()
    committed = True

    print(
        "PRODUCTION_MIGRATION_COMMITTED=YES",
        flush=True
    )

except Exception:

    if db.in_transaction:
        db.rollback()

        print(
            "PRODUCTION_TRANSACTION_ROLLED_BACK=YES",
            flush=True
        )

    raise

finally:
    db.close()

if not committed:
    raise RuntimeError(
        "Migration was not committed"
    )

final = sqlite3.connect(
    database.as_uri()+"?mode=ro",
    uri=True
)

try:

    ok(
        revision(final)==[(NEW,)],
        "Committed revision verified"
    )

    ok(
        integrity(final),
        "Committed database integrity"
    )

    final_schema = schema(final)

    ok(
        all(
            final_schema.get(key)==value
            for key,value in old_schema.items()
        ),
        "Existing schema preserved after commit"
    )

    ok(
        sum(
            kind=="trigger"
            and name.startswith("wccr_maint_")
            for kind,name in final_schema
        )==12,
        "All maintenance triggers persisted"
    )

finally:
    final.close()

print("BACKUP:",backup)
print("FINAL_REVISION:",NEW)
print("CORE_TESTS_PASS="+str(checks))
print("PRODUCTION_MIGRATION_VERIFIED=YES")
print("SCANNER_COMMANDS_SENT=0")