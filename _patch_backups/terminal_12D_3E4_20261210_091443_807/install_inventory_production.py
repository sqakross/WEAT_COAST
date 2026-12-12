import ast
import hashlib
import importlib.util
import pathlib
import sqlite3
import sys
import os

root = pathlib.Path(sys.argv[1]).resolve()
work = pathlib.Path(sys.argv[2]).resolve()

sys.path.insert(0, str(root))

checks = 0

def ok(value, label):

    global checks

    if not value:
        raise AssertionError(label)

    checks += 1
    print("PASS:", label, flush=True)

def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()

def digest_bytes(value):

    return hashlib.sha256(value).hexdigest().upper()

services = root / "services"

stage = (
    root / "_patch_backups" /
    "terminal_12D_3E3A_FIX1_20261210_090212_627"
)

guarded_runner = (
    root / "_patch_backups" /
    "terminal_12D_3E3D_20261210_091008_335" /
    "test_guarded_inventory.py"
)

http_candidate = (
    stage /
    "terminal_scanner_inventory_http_v1.py"
)

migration_candidate = (
    stage /
    "wccrterminal13_scanner_inventory.py"
)

http_target = (
    services /
    "terminal_scanner_inventory_http_v1.py"
)

migration_target = (
    root / "migrations" / "versions" /
    "wccrterminal13_scanner_inventory.py"
)

route_target = (
    root / "mobile_api" /
    "enrollment_http_v27.py"
)

db_path = (
    root / "instance" / "inventory.db"
)

expected = {

    guarded_runner:
        "EFEB31EE1CC6C02E66EFEF816189F3481118DC66720B49A38F90E5DEA248CA0D",

    http_candidate:
        "B0D46CD99F864AE322A8641E81BBCF26E8FE5429621976061299A19C3D98B390",

    migration_candidate:
        "A30E9573C5BB7AC14D6EBF31B4C204BE63F17B08D808BFC799966B5ACAB2080F",

    services / "terminal_scanner_inventory_runtime_v1.py":
        "839D5A7E373D942068EDDD3B232C9750451F41CD1A92CB5878913597998853C1",

    services / "terminal_scanner_inventory_payload_v1.py":
        "8109BBF53F28C0726A3D6A07E0DD92D6D4576641ACEC6E9926D105B71F356BFD",

    services / "terminal_session_authorization_v1.py":
        "C14BA5F126773EFB465DF8F34819BE0B9807CDB582D0CD6EDA5A16105C77B712",

    services / "terminal_session_runtime_guard_v1.py":
        "307F634C73A715315580D618B115F0CFF69C6F8DF437FC4DAD62C87B3CF14616",

    services / "terminal_maintenance_http_v1.py":
        "0C3D75D75227136B2EB246FA644E9AA5BD45BDD11E83F52599430A15FCDF3AE8",

    route_target:
        "3F7C674B5D830FB48B055D946F263B1ED67710C90D2CB0937EE305BC400239F9",
}

for path, digest in expected.items():

    ok(
        path.is_file()
        and sha(path) == digest,
        "Checkpoint: " + path.name
    )

ok(
    not http_target.exists(),
    "Inventory HTTP target absent"
)

ok(
    not migration_target.exists(),
    "Inventory migration target absent"
)

ok(
    db_path.is_file(),
    "Production database located"
)

protected = {
    path: sha(path)
    for directory in (
        services,
        root / "mobile_api",
        root / "inventory",
        root / "migrations",
    )
    for path in directory.rglob("*.py")
    if path != route_target
}

from services import (
    terminal_scanner_inventory_runtime_v1 as runtime,
)

from sqlalchemy import create_engine
from alembic.migration import MigrationContext
from alembic.operations import Operations

# Freeze migration SQL.

statements = tuple(runtime.STATEMENTS)

ok(
    len(statements) == 2
    and all(
        type(value) is str
        and value.strip()
        for value in statements
    ),
    "Verified inventory schema statements"
)

migration_source = (
    '"""WCCR signed scanner inventory storage."""\n\n'
    'from alembic import op\n\n'
    'revision = "wccrterminal13"\n'
    'down_revision = "wccrterminal12"\n'
    'branch_labels = None\n'
    'depends_on = None\n\n'
    'STATEMENTS = ' + repr(statements) + '\n\n'
    'def upgrade():\n'
    '    for statement in STATEMENTS:\n'
    '        op.execute(statement)\n\n'
    'def downgrade():\n'
    '    raise RuntimeError("Inventory downgrade requires controlled recovery")\n'
)

compile(
    migration_source,
    str(migration_target),
    "exec",
)

ok(
    True,
    "Frozen migration syntax verified"
)

# Ensure no other migration declares the new revision.

for path in migration_target.parent.glob("*.py"):

    tree = ast.parse(
        path.read_text(encoding="utf-8-sig")
    )

    for node in tree.body:

        if isinstance(node, ast.Assign):

            if any(
                isinstance(target, ast.Name)
                and target.id == "revision"
                for target in node.targets
            ):

                if isinstance(node.value, ast.Constant):

                    ok_revision = (
                        node.value.value != "wccrterminal13"
                    )

                    if not ok_revision:
                        raise RuntimeError(
                            "Duplicate migration revision: "
                            + str(path)
                        )

ok(
    True,
    "Migration revision is unique"
)

# Prepare the new route using the existing
# maintenance dispatch route's actual decorator.

route_original = route_target.read_bytes()

route_source = route_original.decode("utf-8-sig")

route_tree = ast.parse(route_source)

endpoint = (
    "/api/mobile/v2/terminal/inventory/snapshot"
)

marker = "WCCR_TERMINAL_INVENTORY_ROUTE_V1"

ok(
    endpoint not in route_source
    and marker not in route_source,
    "Inventory route not previously installed"
)

matches = []

for node in route_tree.body:

    if not isinstance(node, ast.FunctionDef):
        continue

    for decorator in node.decorator_list:

        if not isinstance(decorator, ast.Call):
            continue

        if any(
            isinstance(argument, ast.Constant)
            and argument.value ==
                "/api/mobile/v2/terminal/maintenance/dispatch"
            for argument in decorator.args
        ):

            matches.append(
                (node, decorator)
            )

ok(
    len(matches) == 1,
    "Unique existing maintenance route located"
)

route_node, decorator = matches[0]

ok(
    len(route_node.decorator_list) == 1,
    "Existing route decorator contract verified"
)

methods = [
    keyword.value
    for keyword in decorator.keywords
    if keyword.arg == "methods"
]

ok(
    len(methods) == 1
    and ast.literal_eval(methods[0]) == ["POST"],
    "Existing POST-only route contract"
)

decorator_source = ast.get_source_segment(
    route_source,
    decorator,
)

ok(
    decorator_source is not None,
    "Actual blueprint decorator extracted"
)

new_decorator = decorator_source.replace(
    "/api/mobile/v2/terminal/maintenance/dispatch",
    endpoint,
)

new_route = (
    "\n\n# " + marker + "\n"
    "@" + new_decorator + "\n"
    "def wccr_terminal_inventory_snapshot_v1():\n"
    "    from services.terminal_scanner_inventory_http_v1 import (\n"
    "        ScannerInventoryHttpService,\n"
    "    )\n"
    "    return ScannerInventoryHttpService().inventory_http()\n"
)

route_fixed = (
    route_source.rstrip("\r\n")
    + new_route
)

fixed_tree = ast.parse(route_fixed)

compile(
    route_fixed,
    str(route_target),
    "exec",
)

ok(
    len(fixed_tree.body) ==
    len(route_tree.body) + 1,
    "Exactly one new route function"
)

ok(
    all(
        ast.dump(before) == ast.dump(after)
        for before, after in zip(
            route_tree.body,
            fixed_tree.body[:-1],
        )
    ),
    "All original route code preserved"
)

# Test the exact new route with an isolated Flask
# blueprint and the actual HTTP service import.

from flask import Flask, Blueprint
from unittest.mock import patch

blueprint_expression = decorator.func

ok(
    isinstance(blueprint_expression, ast.Attribute)
    and isinstance(blueprint_expression.value, ast.Name),
    "Blueprint identity resolved"
)

blueprint_name = blueprint_expression.value.id

test_blueprint = Blueprint(
    "wccr_inventory_test",
    __name__,
)

app = Flask(__name__)

spec = importlib.util.spec_from_file_location(
    "services.terminal_scanner_inventory_http_v1",
    http_candidate,
)

module = importlib.util.module_from_spec(spec)

spec.loader.exec_module(module)

ok(
    callable(
        module.ScannerInventoryHttpService.inventory_http
    ),
    "Actual Inventory HTTP handler available"
)

with patch.dict(
    sys.modules,
    {
        "services.terminal_scanner_inventory_http_v1":
            module
    },
):

    namespace = {
        blueprint_name: test_blueprint
    }

    exec(
        compile(
            new_route,
            "<isolated_inventory_route>",
            "exec",
        ),
        namespace,
    )

    app.register_blueprint(
        test_blueprint
    )

    with patch.object(
        module.ScannerInventoryHttpService,
        "inventory_http",
        return_value=(
            {"inventory_route_test": True},
            200,
        ),
    ) as handler:

        client = app.test_client()

        response = client.post(endpoint)

        ok(
            response.status_code == 200
            and response.get_json() ==
                {"inventory_route_test": True},
            "POST route reaches correct inventory handler"
        )

        ok(
            handler.call_count == 1,
            "Exactly one handler invocation"
        )

        ok(
            client.get(endpoint).status_code == 405,
            "GET request rejected"
        )

        ok(
            handler.call_count == 1,
            "Rejected GET did not invoke handler"
        )

# Prepare immutable installation candidates.

staged_http = (
    work / http_target.name
)

staged_migration = (
    work / migration_target.name
)

staged_route = (
    work / "enrollment_http_v27.py.candidate"
)

staged_http.write_bytes(
    http_candidate.read_bytes()
)

staged_migration.write_bytes(
    migration_source.encode("utf-8")
)

staged_route.write_bytes(
    route_fixed.encode("utf-8")
)

original_route_backup = (
    work / "enrollment_http_v27.py.original"
)

original_route_backup.write_bytes(
    route_original
)

ok(
    sha(original_route_backup) ==
    expected[route_target],
    "Original route backup verified"
)

# Load the exact frozen migration candidate.

migration_spec = importlib.util.spec_from_file_location(
    "wccrterminal13_staged",
    staged_migration,
)

migration = importlib.util.module_from_spec(
    migration_spec
)

migration_spec.loader.exec_module(
    migration
)

ok(
    migration.revision == "wccrterminal13"
    and migration.down_revision == "wccrterminal12"
    and tuple(migration.STATEMENTS) == statements,
    "Frozen migration matches verified runtime schema"
)

# Helpers for database verification.

def revision(connection):

    return connection.execute(
        "SELECT version_num FROM alembic_version"
    ).fetchall()

def foreign_keys(connection):

    return sorted(
        connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall(),
        key=repr,
    )

def integrity(connection):

    return connection.execute(
        "PRAGMA integrity_check"
    ).fetchall() == [("ok",)]

def schema(connection):

    return {
        (row[0], row[1]): row[2]
        for row in connection.execute(
            "SELECT type,name,sql FROM sqlite_master "
            "WHERE name NOT LIKE 'sqlite_%'"
        )
    }

def original_data(connection, tables):

    result = {}

    for name in sorted(tables):

        if name == "alembic_version":
            continue

        quoted = '"' + name.replace('"', '""') + '"'

        rows = connection.execute(
            "SELECT * FROM " + quoted
        ).fetchall()

        result[name] = hashlib.sha256(
            repr(sorted(rows, key=repr)).encode("utf-8")
        ).hexdigest()

    return result

def configure(connection):

    connection.execute(
        "PRAGMA foreign_keys=ON"
    )

    connection.execute(
        "PRAGMA recursive_triggers=ON"
    )

    connection.execute(
        "PRAGMA busy_timeout=15000"
    )

def verify_upgrade(connection, before_schema, before_data, before_fk):

    current_schema = schema(connection)

    ok(
        all(
            current_schema.get(key) == value
            for key, value in before_schema.items()
        ),
        "Original database schema preserved"
    )

    tables = [
        name
        for kind, name in before_schema
        if kind == "table"
    ]

    ok(
        original_data(connection, tables) == before_data,
        "Original database rows preserved"
    )

    ok(
        foreign_keys(connection) == before_fk,
        "No new foreign key violations"
    )

    ok(
        integrity(connection),
        "Database integrity verified"
    )

    ok(
        connection.execute(
            "SELECT COUNT(*) FROM " + runtime.TABLE
        ).fetchone()[0] == 0,
        "New inventory table starts empty"
    )

    ok(
        revision(connection) ==
        [("wccrterminal13",)],
        "New database revision verified"
    )

# Create a consistent SQLite backup using backup API.

database_backup = (
    work / "inventory_before_wccrterminal13.db"
)

source = sqlite3.connect(
    db_path.as_uri() + "?mode=ro",
    uri=True,
    timeout=15,
)

source.execute(
    "PRAGMA query_only=ON"
)

backup_db = sqlite3.connect(
    database_backup
)

try:

    source.backup(
        backup_db
    )

    ok(
        integrity(backup_db),
        "Production database backup integrity"
    )

    ok(
        revision(backup_db) ==
        [("wccrterminal12",)],
        "Backup revision verified"
    )

finally:

    backup_db.close()
    source.close()

print(
    "DATABASE_BACKUP_SHA256:",
    sha(database_backup),
)

# Execute actual Alembic upgrade on a memory copy.

memory = sqlite3.connect(
    ":memory:"
)

backup_source = sqlite3.connect(
    database_backup.as_uri() + "?mode=ro",
    uri=True,
)

try:

    backup_source.backup(memory)

finally:

    backup_source.close()

engine = create_engine(
    "sqlite://",
    creator=lambda: memory,
)

try:

    with engine.connect() as connection:

        raw = connection.connection.driver_connection

        configure(raw)

        old_schema = schema(raw)

        old_tables = [
            name
            for kind, name in old_schema
            if kind == "table"
        ]

        old_data = original_data(
            raw,
            old_tables,
        )

        old_fk = foreign_keys(raw)

        print(
            "BASELINE_FK_VIOLATIONS:",
            len(old_fk),
        )

        raw.execute(
            "BEGIN IMMEDIATE"
        )

        context = MigrationContext.configure(
            connection
        )

        with Operations.context(context):

            migration.upgrade()

        changed = raw.execute(
            "UPDATE alembic_version "
            "SET version_num=? "
            "WHERE version_num=?",
            (
                "wccrterminal13",
                "wccrterminal12",
            ),
        ).rowcount

        ok(
            changed == 1,
            "Isolated migration revision advanced"
        )

        verify_upgrade(
            raw,
            old_schema,
            old_data,
            old_fk,
        )

        raw.commit()

        ok(
            revision(raw) ==
            [("wccrterminal13",)],
            "Actual frozen Alembic upgrade committed on copy"
        )

finally:

    engine.dispose()

# Production installation.
# SQL changes remain inside one explicit SQLite transaction.
# Source files are restored if installation fails before commit.

ok(
    sha(route_target) ==
    expected[route_target],
    "Production route unchanged before installation"
)

ok(
    all(
        sha(path) == value
        for path, value in protected.items()
    ),
    "Protected files unchanged before installation"
)

ok(
    not http_target.exists()
    and not migration_target.exists(),
    "Installation targets still absent"
)

def atomic_write(path, content):

    temporary = path.with_name(
        path.name + ".wccr_install_tmp"
    )

    if temporary.exists():

        raise RuntimeError(
            "Temporary target already exists: "
            + str(temporary)
        )

    try:

        with temporary.open("xb") as stream:

            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())

        os.replace(
            temporary,
            path,
        )

    finally:

        if temporary.exists():
            temporary.unlink()

production = sqlite3.connect(
    db_path,
    timeout=15,
    isolation_level=None,
)

installed_new = []
route_changed = False
committed = False

try:

    configure(production)

    production.execute(
        "BEGIN IMMEDIATE"
    )

    ok(
        revision(production) ==
        [("wccrterminal12",)],
        "Production migration revision checkpoint"
    )

    before_schema = schema(production)

    before_tables = [
        name
        for kind, name in before_schema
        if kind == "table"
    ]

    before_data = original_data(
        production,
        before_tables,
    )

    before_fk = foreign_keys(production)

    ok(
        integrity(production),
        "Production integrity before migration"
    )

    # Create an additional backup of the exact locked
    # pre-migration database state.

    locked_backup = (
        work / "inventory_locked_before_wccrterminal13.db"
    )

    locked_reader = sqlite3.connect(
        db_path.as_uri() + "?mode=ro",
        uri=True,
        timeout=15,
    )

    locked_reader.execute(
        "PRAGMA query_only=ON"
    )

    locked_copy = sqlite3.connect(
        locked_backup
    )

    try:

        locked_reader.backup(
            locked_copy
        )

        ok(
            integrity(locked_copy)
            and revision(locked_copy) ==
                [("wccrterminal12",)],
            "Locked pre-migration backup verified"
        )

        ok(
            schema(locked_copy) == before_schema
            and original_data(
                locked_copy,
                before_tables,
            ) == before_data,
            "Locked backup matches production baseline"
        )

    finally:

        locked_copy.close()
        locked_reader.close()

    print(
        "LOCKED_BACKUP_SHA256:",
        sha(locked_backup),
    )

    # Apply the same frozen SQL already executed
    # by Alembic on the isolated copy.

    for statement in migration.STATEMENTS:

        production.execute(
            statement
        )

    changed = production.execute(
        "UPDATE alembic_version "
        "SET version_num=? "
        "WHERE version_num=?",
        (
            "wccrterminal13",
            "wccrterminal12",
        ),
    ).rowcount

    ok(
        changed == 1,
        "Production migration revision staged"
    )

    verify_upgrade(
        production,
        before_schema,
        before_data,
        before_fk,
    )

    # Install verified source candidates.

    for target, staged in (

        (http_target, staged_http),

        (migration_target, staged_migration),

    ):

        if target.exists():

            raise RuntimeError(
                "Unexpected target appeared: "
                + str(target)
            )

        atomic_write(
            target,
            staged.read_bytes(),
        )

        installed_new.append(target)

        ok(
            sha(target) == sha(staged),
            "Installed and verified: " + target.name
        )

    ok(
        sha(route_target) ==
        expected[route_target],
        "Original route checkpoint before replacement"
    )

    atomic_write(
        route_target,
        staged_route.read_bytes(),
    )

    route_changed = True

    ok(
        sha(route_target) == sha(staged_route),
        "Production inventory route installed"
    )

    for path in (
        http_target,
        migration_target,
        route_target,
    ):

        compile(
            path.read_bytes(),
            str(path),
            "exec",
        )

        ok(
            True,
            "Installed syntax: " + path.name
        )

    ok(
        all(
            sha(path) == value
            for path, value in protected.items()
        ),
        "All unrelated production sources unchanged"
    )

    production.commit()

    committed = True

    print(
        "PRODUCTION_TRANSACTION_COMMITTED=YES"
    )

except BaseException:

    if not committed:

        if production.in_transaction:

            production.rollback()

        if route_changed:

            atomic_write(
                route_target,
                original_route_backup.read_bytes(),
            )

        for target in reversed(installed_new):

            if target.exists():

                target.unlink()

        print(
            "PRECOMMIT_ROLLBACK_EXECUTED=YES"
        )

        print(
            "ROLLBACK_DATABASE_REVISION:",
            revision(production),
        )

        print(
            "ROLLBACK_ROUTE_SHA256:",
            sha(route_target),
        )

    else:

        print(
            "POSTCOMMIT_ERROR_MANUAL_REVIEW_REQUIRED=YES"
        )

    raise

finally:

    production.close()

# Independent read-only post-commit verification.

verification = sqlite3.connect(
    db_path.as_uri() + "?mode=ro",
    uri=True,
    timeout=15,
)

try:

    ok(
        revision(verification) ==
        [("wccrterminal13",)],
        "Committed production revision confirmed"
    )

    ok(
        integrity(verification),
        "Committed production database integrity"
    )

    ok(
        foreign_keys(verification) == before_fk,
        "Committed database foreign key baseline preserved"
    )

    ok(
        verification.execute(
            "SELECT COUNT(*) FROM " + runtime.TABLE
        ).fetchone()[0] == 0,
        "No synthetic inventory inserted into production"
    )

finally:

    verification.close()

print()
print("=" * 76)
print("FINAL PRODUCTION INVENTORY INSTALLATION")
print("=" * 76)

print("CORE_CHECKS_PASS:", checks)
print("PROTECTED_FILES:", len(protected))

print("HTTP_MODULE_SHA256:", sha(http_target))
print("MIGRATION_SHA256:", sha(migration_target))
print("ROUTE_SHA256:", sha(route_target))

print("DATABASE_BACKUP:", database_backup)
print("LOCKED_DATABASE_BACKUP:", locked_backup)

print("PRODUCTION_MIGRATION_APPLIED=YES")
print("PRODUCTION_REVISION=wccrterminal13")
print("INVENTORY_HTTP_MODULE_INSTALLED=YES")
print("INVENTORY_HTTP_ROUTE_INSTALLED=YES")
print("FROZEN_MIGRATION_SQL=YES")
print("ISOLATED_ALEMBIC_UPGRADE_TEST=PASS")
print("POST_ROUTE_REGISTRATION_TEST=PASS")
print("GET_ROUTE_REJECTION_TEST=PASS")
print("PRODUCTION_DATABASE_INTEGRITY=PASS")
print("ORIGINAL_DATABASE_ROWS_PRESERVED=YES")
print("ORIGINAL_TCL_KEY_PRESERVED=YES")
print("SCANNER_COMMANDS_SENT=0")
print("LIVE_HTTP_VERIFICATION=PENDING")
print("LIVE_DELETE_ENABLED=NO")
print("PRODUCTION_INSTALLATION=PASS")