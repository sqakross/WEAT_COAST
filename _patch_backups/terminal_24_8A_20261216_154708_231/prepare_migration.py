import ast
import hashlib
import sqlite3
import sys

from pathlib import Path
from alembic.script import ScriptDirectory

root = Path(sys.argv[1])
stage = Path(sys.argv[2])
candidate = Path(sys.argv[3])

sys.path.insert(0, str(root))


def check(condition, label):

    if not condition:
        raise AssertionError(label)

    print("PASS:", label, flush=True)


def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()


protected = {
    p: sha(p)
    for p in (root / "services").glob("terminal_*.py")
}

protected.update({
    p: sha(p)
    for p in (root / "migrations" / "versions").glob("*.py")
})

protected[root / "app.py"] = sha(root / "app.py")

candidate_hash = sha(candidate)

from services import terminal_employee_delete_scope_v1 as scope
from services import terminal_employee_delete_intent_v1 as intent
from services import terminal_admin_replacement_continuation_v1 as continuation

check(
    sha(Path(scope.__file__))
    == "BB58217CCCDAED0E19DF9461770A441865EB7FE4773A6FFF91C2AA697382CE6A",
    "Exact durable authorization scope checkpoint",
)

check(
    sha(Path(continuation.__file__))
    == "F2594B48DF69BD88CCF4F64048E0EF776285DD07391EF1FBEBB1D0D4CEB465F7",
    "Exact replacement continuation checkpoint",
)

check(
    sha(Path(intent.__file__))
    == "A187563895EB0859AD16315F38B062D485136C0D0F5173B6C0CAA2BCD4420887",
    "Exact employee delete intent checkpoint",
)

print("\nCORE 1: MIGRATION REVISION CHAIN")

scripts = ScriptDirectory(
    str(root / "migrations")
)

heads = scripts.get_heads()

check(
    len(heads) == 1,
    "Unique Alembic source head",
)

parent = heads[0]
revision = "wccrterminal_nativeadmin01"

check(
    revision != parent,
    "New revision differs from parent",
)

check(
    all(
        item.revision != revision
        for item in scripts.walk_revisions()
    ),
    "New migration revision is unique",
)

print("DOWN REVISION:", parent)
print("NEW REVISION:", revision)

# Freeze the verified SQL inside the migration.
# Future service changes cannot change this revision.

statements = (
    scope.SCHEMA,
    scope.UPDATE_TRIGGER,
    scope.DELETE_TRIGGER,
    continuation.SCHEMA,
)

check(
    all(
        isinstance(sql, str) and sql.strip()
        for sql in statements
    ),
    "Complete migration SQL available",
)

migration_source = f'''"""Native terminal administration persistence."""

from alembic import op

revision = {revision!r}
down_revision = {parent!r}
branch_labels = None
depends_on = None

STATEMENTS = {statements!r}


def upgrade():

    for statement in STATEMENTS:
        op.execute(statement)


def downgrade():

    raise RuntimeError(
        "Automatic downgrade prohibited: "
        "native fingerprint authorization history must be preserved"
    )
'''

migration_path = stage / (
    revision + ".py"
)

migration_path.write_text(
    migration_source,
    encoding="utf-8",
)

ast.parse(migration_source)

compile(
    migration_source,
    str(migration_path),
    "exec",
)

check(
    migration_path.exists(),
    "Migration candidate generated",
)

print("\nCORE 2: ACTUAL ALEMBIC MIGRATION")

from sqlalchemy import create_engine
from alembic.migration import MigrationContext
from alembic.operations import Operations

engine = create_engine("sqlite:///:memory:")

namespace = {}

exec(
    compile(
        migration_source,
        str(migration_path),
        "exec",
    ),
    namespace,
)

with engine.connect() as conn:

    conn.exec_driver_sql("PRAGMA foreign_keys=ON")
    conn.exec_driver_sql("PRAGMA recursive_triggers=ON")

    check(
        conn.exec_driver_sql(
            "PRAGMA database_list"
        ).fetchone()[2] == "",
        "Isolated memory database only",
    )

    # Create the existing parent table using its actual
    # production schema, not a fabricated substitute.

    conn.exec_driver_sql(intent.SCHEMA)

    conn.commit()

    with conn.begin():

        context = MigrationContext.configure(conn)

        with Operations.context(context):

            namespace["upgrade"]()

    tables = {
        row[0]
        for row in conn.exec_driver_sql(
            "SELECT name FROM sqlite_master "
            "WHERE type='table'"
        )
    }

    check(
        scope.TABLE in tables,
        "Durable authorization scope table created",
    )

    check(
        continuation.TABLE in tables,
        "Replacement continuation table created",
    )

    triggers = {
        row[0]
        for row in conn.exec_driver_sql(
            "SELECT name FROM sqlite_master "
            "WHERE type='trigger'"
        )
    }

    check(
        "wccr_delete_scope_no_update_v1" in triggers,
        "Immutable scope update guard installed",
    )

    check(
        "wccr_delete_scope_no_delete_v1" in triggers,
        "Immutable scope delete guard installed",
    )

    foreign_keys = conn.exec_driver_sql(
        f"PRAGMA foreign_key_list({scope.TABLE})"
    ).fetchall()

    check(
        any(
            row[2] == intent.TABLE
            and row[3] == "intent_id"
            and row[4] == "intent_id"
            for row in foreign_keys
        ),
        "Exact delete intent foreign key preserved",
    )

    check(
        conn.exec_driver_sql(
            f"SELECT COUNT(*) FROM {scope.TABLE}"
        ).scalar() == 0,
        "Scope table initially empty",
    )

    check(
        conn.exec_driver_sql(
            f"SELECT COUNT(*) FROM {continuation.TABLE}"
        ).scalar() == 0,
        "Continuation table initially empty",
    )

    check(
        conn.exec_driver_sql(
            "PRAGMA integrity_check"
        ).scalar() == "ok",
        "SQLite integrity",
    )

    check(
        conn.exec_driver_sql(
            "PRAGMA foreign_key_check"
        ).fetchall() == [],
        "SQLite foreign key integrity",
    )

    conn.rollback()

engine.dispose()

print("\nCORE 3: TRANSACTIONAL DDL ROLLBACK")

db = sqlite3.connect(":memory:")

db.execute("PRAGMA foreign_keys=ON")
db.execute("PRAGMA recursive_triggers=ON")

db.execute(intent.SCHEMA)
db.commit()

db.execute("BEGIN IMMEDIATE")

try:

    for sql in statements:

        db.execute(sql)

    raise RuntimeError("Injected migration failure")

except RuntimeError as exc:

    check(
        str(exc) == "Injected migration failure",
        "Injected migration failure reached",
    )

    db.rollback()

remaining = {
    row[0]
    for row in db.execute(
        "SELECT name FROM sqlite_master "
        "WHERE type='table'"
    )
}

check(
    scope.TABLE not in remaining,
    "Failed migration scope table rolled back",
)

check(
    continuation.TABLE not in remaining,
    "Failed migration continuation table rolled back",
)

check(
    intent.TABLE in remaining,
    "Existing parent table preserved",
)

check(
    not db.in_transaction,
    "No leaked migration transaction",
)

db.close()

print("\nCORE 4: PRODUCTION INTEGRITY")

for path, expected in protected.items():

    check(
        sha(path) == expected,
        "Production unchanged: " + path.name,
    )

check(
    sha(candidate) == candidate_hash,
    "Final HTTP candidate unchanged",
)

print("\nMIGRATION CANDIDATE:", migration_path)
print("MIGRATION SHA256:", sha(migration_path))
print("ALEMBIC SOURCE HEAD:", parent)
print("PRODUCTION DATABASE REVISION: NOT CHECKED")

print("\nMIGRATION SOURCE:")
print(migration_source)

print("=" * 76)
print("MIGRATION REVISION CHAIN: PASS")
print("ACTUAL ALEMBIC DDL: PASS")
print("IMMUTABLE SCOPE GUARDS: PASS")
print("MIGRATION ROLLBACK: PASS")
print("PRODUCTION INTEGRITY: PASS")
print("RESULT: STEP 24.8A PASS")
print("=" * 76)