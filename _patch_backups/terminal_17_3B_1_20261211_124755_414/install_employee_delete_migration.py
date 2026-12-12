import sys
import ast
import sqlite3
import hashlib
from pathlib import Path
from types import SimpleNamespace

root = Path(sys.argv[1])
backup = Path(sys.argv[2])

sys.path.insert(0, str(root))
sys.dont_write_bytecode = True

versions = root / "migrations/versions"

revision = "wccrterminal14"

target = versions / (
    revision + "_employee_delete_storage.py"
)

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
    "services/terminal_maintenance_approval_v1.py":
        "B80449CFBFD50250096DC085BDDDCBE5A2863BFB9E1F68645BCFB47BA08E459F",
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

def revision_graph():
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    config = Config()

    config.set_main_option(
        "script_location",
        str(root / "migrations")
    )

    scripts = ScriptDirectory.from_config(config)

    heads = tuple(scripts.get_heads())

    revisions = {
        item.revision
        for item in scripts.walk_revisions()
    }

    return heads, revisions

def original_schema(path):
    tree = ast.parse(
        path.read_text(encoding="utf-8-sig")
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

    return ast.literal_eval(nodes[0])

installed = False

print("=" * 80)
print("WCCR TERMINAL - STEP 17.3B.1")
print("EMPLOYEE DELETE SCHEMA MIGRATION")
print("MODE: MIGRATION SOURCE INSTALL + ISOLATED TEST")
print("PRODUCTION DATABASE MODIFIED: NO")
print("LIVE DISPATCH ENABLED: NO")
print("=" * 80)

try:
    check(versions.is_dir(), "Migration directory exists")
    check(not target.exists(), "New migration target absent")

    for relative, expected in protected.items():
        check(
            sha(root / relative) == expected,
            "Checkpoint: " + relative
        )

    migration_hashes = {
        path: sha(path)
        for path in versions.glob("*.py")
    }

    heads, existing_revisions = revision_graph()

    check(
        len(heads) == 1,
        "Unique Alembic head"
    )

    previous = heads[0]

    print("CURRENT HEAD:", previous)

    check(
        previous == "wccrterminal13",
        "Expected terminal migration predecessor"
    )

    check(
        revision not in existing_revisions,
        "New revision identifier available"
    )

    check(
        len(revision) <= 32,
        "Alembic revision length valid"
    )

    source = '''"""Employee fingerprint deletion storage.

Revision ID: wccrterminal14
Revises: __PREVIOUS__

Adds immutable employee deletion identity storage.
Does not activate employee deletion HTTP endpoints.
"""

from alembic import op

from services.terminal_employee_delete_storage_v1 import (
    STATEMENTS,
)

revision = "wccrterminal14"
down_revision = "__PREVIOUS__"
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()

    if bind.dialect.name != "sqlite":
        raise RuntimeError(
            "Employee deletion storage requires SQLite"
        )

    for statement in STATEMENTS:
        op.execute(statement)

    violations = bind.exec_driver_sql(
        "PRAGMA foreign_key_check("
        "wccr_terminal_employee_delete_v1)"
    ).fetchall()

    if violations:
        raise RuntimeError(
            "Employee deletion foreign key violation"
        )


def downgrade():
    raise RuntimeError(
        "Employee deletion history is protected. "
        "Automatic destructive downgrade is disabled."
    )
'''.replace("__PREVIOUS__", previous)

    namespace = {}

    exec(
        compile(source, str(target), "exec"),
        namespace
    )

    check(True, "Migration Python syntax and imports")

    from services.terminal_employee_delete_storage_v1 import (
        STATEMENTS,
        TABLE as EMPLOYEE_TABLE,
    )

    from services.terminal_maintenance_approval_v1 import (
        SCHEMA,
        INDEX,
        TABLE as APPROVAL_TABLE,
    )

    fingerprint_schema = original_schema(
        root / (
            "migrations/versions/"
            "wccrterminal01_fingerprint_terminal_v1.py"
        )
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

        db.execute("BEGIN IMMEDIATE")

        for statement in fingerprint_schema:
            db.execute(statement)

        db.execute(SCHEMA)
        db.execute(INDEX)

        db.commit()

        def schema_objects():
            return db.execute("""
                SELECT type,name,tbl_name,sql
                FROM sqlite_master
                ORDER BY type,name
            """).fetchall()

        original_objects = schema_objects()

        original_tables = {
            row[1]
            for row in original_objects
            if row[0] == "table"
        }

        original_counts = {
            table: db.execute(
                'SELECT COUNT(*) FROM "' +
                table.replace('"','""') + '"'
            ).fetchone()[0]
            for table in original_tables
        }

        class TestBind:

            dialect = SimpleNamespace(
                name="sqlite"
            )

            def exec_driver_sql(self, statement):
                return db.execute(statement)

        class TestOperations:

            def get_bind(self):
                return TestBind()

            def execute(self, statement):
                return db.execute(statement)

        namespace["op"] = TestOperations()

        db.execute("BEGIN IMMEDIATE")

        namespace["upgrade"]()

        check(
            db.execute("""
                SELECT COUNT(*)
                FROM sqlite_master
                WHERE type='table'
                  AND name=?
            """, (EMPLOYEE_TABLE,)).fetchone()[0] == 1,
            "Migration creates employee deletion table"
        )

        columns = {
            row[1]
            for row in db.execute(
                "PRAGMA table_info(" + EMPLOYEE_TABLE + ")"
            )
        }

        check(
            columns == {
                "approval_id",
                "binding_id",
                "terminal_id",
                "user_id",
                "finger_slot",
                "fingerprint_id",
                "binding_verified_at",
                "snapshot_request_id",
                "created_at",
            },
            "All nine employee deletion columns verified"
        )

        foreign_keys = {
            (row[2],row[3],row[4],row[6])
            for row in db.execute(
                "PRAGMA foreign_key_list("
                + EMPLOYEE_TABLE + ")"
            )
        }

        check(
            foreign_keys == {
                (
                    APPROVAL_TABLE,
                    "approval_id",
                    "approval_id",
                    "RESTRICT",
                ),
                (
                    "wccr_terminal_fingerprint_v1",
                    "binding_id",
                    "id",
                    "RESTRICT",
                ),
                (
                    "wccr_terminals_v1",
                    "terminal_id",
                    "id",
                    "RESTRICT",
                ),
                (
                    "user",
                    "user_id",
                    "id",
                    "RESTRICT",
                ),
            },
            "All four protected foreign keys verified"
        )

        triggers = {
            row[0]
            for row in db.execute("""
                SELECT name
                FROM sqlite_master
                WHERE type='trigger'
                  AND tbl_name=?
            """, (EMPLOYEE_TABLE,))
        }

        check(
            triggers == {
                "terminal_employee_delete_insert_guard_v1",
                "terminal_employee_delete_update_guard_v1",
                "terminal_employee_delete_delete_guard_v1",
            },
            "All employee identity protection triggers verified"
        )

        indexes = {
            row[1]
            for row in db.execute(
                "PRAGMA index_list("
                + EMPLOYEE_TABLE + ")"
            )
        }

        check(
            {
                "ix_terminal_employee_delete_binding_v1",
                "ix_terminal_employee_delete_user_v1",
            }.issubset(indexes),
            "Employee deletion lookup indexes verified"
        )

        check(
            set(original_objects).issubset(
                set(schema_objects())
            ),
            "Existing database schema unchanged"
        )

        for table, expected in original_counts.items():

            actual = db.execute(
                'SELECT COUNT(*) FROM "' +
                table.replace('"','""') + '"'
            ).fetchone()[0]

            check(
                actual == expected,
                "Existing table preserved: " + table
            )

        check(
            db.execute(
                "PRAGMA foreign_key_check"
            ).fetchall() == [],
            "Foreign key integrity"
        )

        before_downgrade = schema_objects()

        try:
            namespace["downgrade"]()
        except RuntimeError as error:
            check(
                "destructive downgrade is disabled"
                in str(error),
                "Destructive downgrade rejected"
            )
        else:
            raise RuntimeError(
                "Destructive downgrade accepted"
            )

        check(
            schema_objects() == before_downgrade,
            "Rejected downgrade leaves schema unchanged"
        )

        db.rollback()

        check(
            schema_objects() == original_objects,
            "Migration transaction rollback verified"
        )

        # Verify unsupported database rejection.

        class UnsupportedOperations:

            def get_bind(self):
                return SimpleNamespace(
                    dialect=SimpleNamespace(
                        name="postgresql"
                    )
                )

            def execute(self, statement):
                raise AssertionError(
                    "Unexpected schema modification"
                )

        namespace["op"] = UnsupportedOperations()

        try:
            namespace["upgrade"]()
        except RuntimeError as error:
            check(
                "requires SQLite" in str(error),
                "Unsupported database rejected"
            )
        else:
            raise RuntimeError(
                "Unsupported database accepted"
            )

    finally:
        db.close()

    payload = source.encode("utf-8")

    staged = backup / target.name
    staged.write_bytes(payload)

    check(
        staged.read_bytes() == payload,
        "Staged migration verified"
    )

    for relative, expected in protected.items():
        check(
            sha(root / relative) == expected,
            "Protected source unchanged: " + relative
        )

    for path, expected in migration_hashes.items():
        if sha(path) != expected:
            raise RuntimeError(
                "Existing migration changed: " + str(path)
            )

    check(
        True,
        "All existing migration files unchanged"
    )

    with target.open("xb") as output:
        installed = True
        output.write(payload)

    check(
        target.read_bytes() == payload,
        "Installed migration verified"
    )

    compile(
        target.read_bytes(),
        str(target),
        "exec"
    )

    new_heads, new_revisions = revision_graph()

    check(
        new_heads == (revision,),
        "New migration is unique Alembic head"
    )

    check(
        new_revisions == existing_revisions | {revision},
        "Complete migration chain preserved"
    )

    print("PREVIOUS HEAD:", previous)
    print("NEW HEAD:", revision)
    print("INSTALLED:", target)
    print("SHA256:", sha(target))
    print("PRODUCTION MIGRATION APPLIED: NO")
    print("PRODUCTION DATABASE MODIFIED: NO")
    print("LIVE ATTENDANCE INTEGRATION: NO")
    print("LIVE DISPATCH ENABLED: NO")
    print("ERP RESTART REQUIRED: NO")
    print("RESULT: PASS")

except BaseException as error:

    if installed and target.exists():
        target.unlink()
        print("ROLLBACK: New migration removed")

    print("FAIL:", repr(error))
    print("RESULT: FAIL")
    sys.exit(1)
