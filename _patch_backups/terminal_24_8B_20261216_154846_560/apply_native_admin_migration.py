import ast
import hashlib
import os
import shutil
import sqlite3
import sys

from pathlib import Path
from contextlib import closing

from alembic.script import ScriptDirectory
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine

root = Path(sys.argv[1]).resolve()
stage = Path(sys.argv[2]).resolve()
migration = Path(sys.argv[3]).resolve()
candidate = Path(sys.argv[4]).resolve()

sys.path.insert(0, str(root))

PARENT = "wccrterminal15"
REVISION = "wccrterminal_nativeadmin01"

SCOPE = "wccr_terminal_employee_delete_scope_v1"
CONTINUATION = "wccr_terminal_admin_replacement_continuation_v1"
INTENT = "wccr_terminal_employee_delete_intent_v1"

EXPECTED_MIGRATION = (
    "418AC4DF7B4BCD387DBB7191BE3C602BE"
    "1F17098976D77FAAC47C69099F3A2C4"
)

EXPECTED_HTTP = (
    "A1D64CA90EE797EB5303A4517006BF4A27"
    "E615763BA4719EA38A385F8D70508F"
)


def check(condition, label):

    if not condition:
        raise RuntimeError(label)

    print("PASS:", label, flush=True)


def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()


def readonly(path):

    return sqlite3.connect(
        path.as_uri() + "?mode=ro",
        uri=True,
        timeout=30,
    )


def revision(conn):

    return tuple(
        row[0]
        for row in conn.execute(
            "SELECT version_num FROM alembic_version"
        )
    )


def objects(conn):

    return {
        row[0]: row[1]
        for row in conn.execute(
            "SELECT name, type FROM sqlite_master"
        )
    }


def integrity(conn):

    return conn.execute(
        "PRAGMA integrity_check"
    ).fetchall() == [("ok",)]


def fk_errors(conn):

    return sorted(
        repr(tuple(row))
        for row in conn.execute(
            "PRAGMA foreign_key_check"
        )
    )


def schema_fingerprint(conn):

    return conn.execute(
        "SELECT type,name,tbl_name,sql "
        "FROM sqlite_master "
        "ORDER BY type,name"
    ).fetchall()


def table_counts(conn):

    result = {}

    for name, kind in objects(conn).items():

        if kind != "table":
            continue

        if name.startswith("sqlite_"):
            continue

        quoted = '"' + name.replace('"', '""') + '"'

        result[name] = conn.execute(
            "SELECT COUNT(*) FROM " + quoted
        ).fetchone()[0]

    return result


print("\nCORE 1: CHECKPOINTS")

check(
    sha(migration) == EXPECTED_MIGRATION,
    "Exact verified migration",
)

check(
    sha(candidate) == EXPECTED_HTTP,
    "Exact verified HTTP candidate",
)

scripts = ScriptDirectory(
    str(root / "migrations")
)

check(
    scripts.get_heads() == [PARENT],
    "Expected Alembic source head",
)

target = (
    root / "migrations" / "versions"
    / migration.name
)

check(
    not target.exists(),
    "Migration not previously installed",
)

protected = {
    p: sha(p)
    for p in (root / "services").glob("terminal_*.py")
}

protected[root / "app.py"] = sha(root / "app.py")

print("\nCORE 2: DATABASE DISCOVERY")

# Do not import app.py: application startup has side effects.

app_source = (
    root / "app.py"
).read_text(encoding="utf-8-sig")

tree = ast.parse(app_source)

print("DATABASE CONFIGURATION REFERENCES:")

for node in ast.walk(tree):

    if not isinstance(node, (ast.Assign, ast.AnnAssign)):
        continue

    segment = ast.get_source_segment(
        app_source,
        node,
    ) or ""

    if "SQLALCHEMY_DATABASE_URI" in segment:

        print(segment)


excluded = {
    "_patch_backups",
    ".venv",
    "venv",
    ".git",
    "__pycache__",
    "node_modules",
    "backups",
    "backup",
    "tests",
    "test",
}

matches = []

for directory, dirs, files in os.walk(root):

    dirs[:] = [
        d for d in dirs
        if d.lower() not in excluded
        and not d.lower().startswith("backup")
        and not d.lower().startswith("_backup")
    ]

    for filename in files:

        path = Path(directory) / filename

        if path.suffix.lower() not in {
            ".db", ".sqlite", ".sqlite3"
        }:
            continue

        if any(
            word in filename.lower()
            for word in (
                "backup",
                "test",
                "copy",
                "snapshot",
            )
        ):
            continue

        try:

            with closing(readonly(path)) as conn:

                schema = objects(conn)

                required = {
                    "alembic_version",
                    "user",
                    "work_order",
                    INTENT,
                    "wccr_terminals_v1",
                }

                if not required <= set(schema):
                    continue

                rev = revision(conn)

                print("DATABASE CANDIDATE:", path)
                print("REVISION:", rev)

                if rev == (PARENT,):

                    matches.append(path.resolve())

        except sqlite3.Error:

            continue

check(
    len(matches) == 1,
    "Exactly one matching production database candidate",
)

database = matches[0]

print("SELECTED DATABASE:", database)

# Confirm the database path explicitly before any write.

confirmation = stage / "confirmed_database.txt"

if not confirmation.exists():

    confirmation.write_text(
        str(database),
        encoding="utf-8",
    )

    print("DATABASE PATH CONFIRMATION REQUIRED")
    print("RESULT: DATABASE PREFLIGHT PASS")
    sys.exit(10)

check(
    confirmation.read_text(
        encoding="utf-8-sig"
    ).strip() == str(database),
    "Operator confirmed exact production database",
)

print("\nCORE 3: VERIFIED ONLINE BACKUP")

backup = stage / "production_before_native_admin.sqlite3"

check(
    not backup.exists(),
    "Fresh backup destination",
)

with closing(readonly(database)) as source:

    check(
        revision(source) == (PARENT,),
        "Production revision matches expected parent",
    )

    check(
        SCOPE not in objects(source)
        and CONTINUATION not in objects(source),
        "Native admin tables not previously installed",
    )

    check(
        integrity(source),
        "Production SQLite integrity before migration",
    )

    with closing(sqlite3.connect(str(backup))) as destination:

        source.backup(
            destination,
            pages=256,
            sleep=0.1,
        )

        destination.commit()

with closing(readonly(backup)) as saved:

    check(
        integrity(saved),
        "Backup SQLite integrity",
    )

    check(
        revision(saved) == (PARENT,),
        "Backup revision verified",
    )

    check(
        INTENT in objects(saved),
        "Backup contains existing delete intent table",
    )

print("BACKUP:", backup)
print("BACKUP SHA256:", sha(backup))

print("\nCORE 4: ATOMIC PRODUCTION MIGRATION")

namespace = {}

exec(
    compile(
        migration.read_text(encoding="utf-8-sig"),
        str(migration),
        "exec",
    ),
    namespace,
)

check(
    namespace["revision"] == REVISION
    and namespace["down_revision"] == PARENT,
    "Exact migration metadata",
)

engine = create_engine(
    "sqlite://",
    creator=lambda: sqlite3.connect(
        str(database),
        timeout=30,
    ),
)

installed = False
committed = False

try:

    with engine.connect() as conn:

        conn.exec_driver_sql(
            "PRAGMA foreign_keys=ON"
        )

        conn.exec_driver_sql(
            "PRAGMA recursive_triggers=ON"
        )

        conn.exec_driver_sql(
            "PRAGMA busy_timeout=30000"
        )

        conn.commit()

        raw = conn.connection.driver_connection

        conn.exec_driver_sql("BEGIN IMMEDIATE")

        check(
            raw.in_transaction,
            "Actual SQLite write transaction active",
        )

        check(
            revision(raw) == (PARENT,),
            "Revision rechecked under write lock",
        )

        check(
            SCOPE not in objects(raw)
            and CONTINUATION not in objects(raw),
            "Target schema still absent",
        )

        before_fk = fk_errors(raw)
        before_counts = table_counts(raw)

        print(
            "EXISTING FOREIGN KEY VIOLATIONS:",
            len(before_fk),
        )

        context = MigrationContext.configure(
            conn,
            opts={"transactional_ddl": True},
        )

        with Operations.context(context):

            namespace["upgrade"]()

        schema = objects(raw)

        check(
            schema.get(SCOPE) == "table",
            "Authorization scope table installed",
        )

        check(
            schema.get(CONTINUATION) == "table",
            "Replacement continuation table installed",
        )

        check(
            schema.get(
                "wccr_delete_scope_no_update_v1"
            ) == "trigger",
            "Immutable update trigger installed",
        )

        check(
            schema.get(
                "wccr_delete_scope_no_delete_v1"
            ) == "trigger",
            "Immutable delete trigger installed",
        )

        after_counts = table_counts(raw)

        check(
            all(
                after_counts.get(name) == count
                for name, count in before_counts.items()
            ),
            "All existing table row counts preserved",
        )

        check(
            after_counts[SCOPE] == 0
            and after_counts[CONTINUATION] == 0,
            "New native admin tables initially empty",
        )

        check(
            fk_errors(raw) == before_fk,
            "No new foreign key violations",
        )

        result = conn.exec_driver_sql(
            "UPDATE alembic_version "
            "SET version_num=? "
            "WHERE version_num=?",
            (REVISION, PARENT),
        )

        check(
            result.rowcount == 1,
            "Exactly one Alembic revision updated",
        )

        check(
            revision(raw) == (REVISION,),
            "New revision verified before commit",
        )

        # Install the exact tested migration source.
        # No existing migration files are overwritten.

        with target.open("xb") as output:

            installed = True
            output.write(migration.read_bytes())
            output.flush()
            os.fsync(output.fileno())

        check(
            sha(target) == EXPECTED_MIGRATION,
            "Installed migration source verified",
        )

        check(
            ScriptDirectory(
                str(root / "migrations")
            ).get_heads() == [REVISION],
            "New Alembic source head verified",
        )

        conn.commit()

        committed = True

        print("PRODUCTION MIGRATION COMMITTED")

except BaseException:

    if installed and not committed:

        # Never remove the revision file if the database
        # may already have committed the new revision.

        with closing(readonly(database)) as verify:

            current = revision(verify)

        if current == (PARENT,):

            target.unlink()

            print("Uncommitted migration source removed")

        else:

            print(
                "WARNING: Migration source retained; "
                "database revision requires verification"
            )

    raise

finally:

    engine.dispose()

print("\nCORE 5: FINAL PRODUCTION VERIFICATION")

with closing(readonly(database)) as conn:

    check(
        revision(conn) == (REVISION,),
        "Production revision verified after commit",
    )

    check(
        integrity(conn),
        "Production SQLite integrity after migration",
    )

    schema = objects(conn)

    check(
        SCOPE in schema and CONTINUATION in schema,
        "Both production tables persisted",
    )

for path, expected in protected.items():

    check(
        sha(path) == expected,
        "Protected source unchanged: " + path.name,
    )

check(
    sha(candidate) == EXPECTED_HTTP,
    "HTTP candidate unchanged",
)

check(
    sha(target) == EXPECTED_MIGRATION,
    "Installed migration checkpoint verified",
)

print("=" * 76)
print("PRODUCTION BACKUP: PASS")
print("PRODUCTION MIGRATION: PASS")
print("PRODUCTION REVISION:", REVISION)
print("PRODUCTION INTEGRITY: PASS")
print("HTTP ROUTES ACTIVATED: NO")
print("RESULT: STEP 24.8B MIGRATION PASS")
print("=" * 76)