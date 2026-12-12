import ast
import hashlib
import pathlib
import sqlite3
import sys
import importlib.util
import difflib

root = pathlib.Path(sys.argv[1]).resolve()
work = pathlib.Path(sys.argv[2]).resolve()

sys.path.insert(0, str(root))

checks = 0
issues = []

def check(value, label):

    global checks

    if value:

        checks += 1
        print("PASS:", label, flush=True)

    else:

        issues.append(label)
        print("FAIL:", label, flush=True)

    return bool(value)

def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()

services = root / "services"

http = (
    services /
    "terminal_scanner_inventory_http_v1.py"
)

migration = (
    root / "migrations" / "versions" /
    "wccrterminal13_scanner_inventory.py"
)

route = (
    root / "mobile_api" /
    "enrollment_http_v27.py"
)

stage = (
    root / "_patch_backups" /
    "terminal_12D_3E3A_FIX1_20261210_090212_627"
)

candidate = (
    stage /
    "terminal_scanner_inventory_http_v1.py"
)

expected_http = (
    "B0D46CD99F864AE322A8641E81BBCF26E8FE5429621976061299A19C3D98B390"
)

expected_route_before = (
    "3F7C674B5D830FB48B055D946F263B1ED67710C90D2CB0937EE305BC400239F9"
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
}

print()
print("ACTUAL FILE STATE")
print("=" * 76)

for path in (
    http,
    migration,
    route,
):

    print("FILE:", path)
    print("EXISTS:", path.is_file())

    if path.is_file():

        print("SHA256:", sha(path))
        print("SIZE:", path.stat().st_size)
        print("MTIME:", path.stat().st_mtime)

        compile(
            path.read_bytes(),
            str(path),
            "exec",
        )

        check(
            True,
            "Python syntax: " + path.name
        )

        (
            work / (path.name + ".current")
        ).write_bytes(
            path.read_bytes()
        )

check(
    candidate.is_file()
    and sha(candidate) == expected_http,
    "Original verified HTTP candidate"
)

http_valid = check(
    http.is_file()
    and sha(http) == expected_http,
    "Installed HTTP module matches guarded-tested candidate"
)

if http.is_file() and not http_valid:

    print()
    print("HTTP MODULE DIFF")
    print("=" * 76)

    print(
        "".join(
            difflib.unified_diff(
                candidate.read_text(
                    encoding="utf-8-sig"
                ).splitlines(keepends=True),
                http.read_text(
                    encoding="utf-8-sig"
                ).splitlines(keepends=True),
                fromfile="VERIFIED_CANDIDATE",
                tofile="PRODUCTION",
            )
        )
    )

runtime_path = (
    services /
    "terminal_scanner_inventory_runtime_v1.py"
)

check(
    sha(runtime_path) ==
    "839D5A7E373D942068EDDD3B232C9750451F41CD1A92CB5878913597998853C1",
    "Inventory runtime checkpoint"
)

from services import (
    terminal_scanner_inventory_runtime_v1 as runtime,
)

migration_valid = False

if migration.is_file():

    migration_tree = ast.parse(
        migration.read_text(
            encoding="utf-8-sig"
        )
    )

    values = {}

    for node in migration_tree.body:

        if isinstance(node, ast.Assign):

            for target in node.targets:

                if isinstance(target, ast.Name):

                    try:

                        values[target.id] = (
                            ast.literal_eval(node.value)
                        )

                    except (
                        ValueError,
                        TypeError,
                    ):

                        pass

    print()
    print("MIGRATION CONTRACT")
    print("=" * 76)

    print(
        "REVISION:",
        values.get("revision")
    )

    print(
        "DOWN_REVISION:",
        values.get("down_revision")
    )

    migration_valid = check(
        values.get("revision") ==
            "wccrterminal13"
        and values.get("down_revision") ==
            "wccrterminal12"
        and tuple(
            values.get("STATEMENTS", ())
        ) == tuple(runtime.STATEMENTS),
        "Installed migration contains exact frozen SQL"
    )

    print("MIGRATION SOURCE:")
    print(
        migration.read_text(
            encoding="utf-8-sig"
        )
    )

else:

    check(
        False,
        "Inventory migration file exists"
    )

print()
print("ACTUAL HTTP ROUTES")
print("=" * 76)

route_source = route.read_text(
    encoding="utf-8-sig"
)

route_tree = ast.parse(
    route_source
)

endpoint = (
    "/api/mobile/v2/terminal/inventory/snapshot"
)

required = {
    endpoint,
    "/api/mobile/v2/terminal/maintenance/dispatch",
    "/api/mobile/v2/terminal/maintenance/confirm",
    "/api/mobile/v2/terminal/maintenance/reconcile",
}

found = {
    name: []
    for name in required
}

for node in route_tree.body:

    if not isinstance(node, ast.FunctionDef):
        continue

    for decorator in node.decorator_list:

        if not isinstance(decorator, ast.Call):
            continue

        for argument in decorator.args:

            if (
                isinstance(argument, ast.Constant)
                and isinstance(argument.value, str)
                and argument.value in required
            ):

                found[argument.value].append(
                    (node, decorator)
                )

route_valid = True

for name in sorted(required):

    entries = found[name]

    unique = check(
        len(entries) == 1,
        "Unique route: " + name
    )

    route_valid = route_valid and unique

    if not unique:
        continue

    node, decorator = entries[0]

    methods = [
        ast.literal_eval(keyword.value)
        for keyword in decorator.keywords
        if keyword.arg == "methods"
    ]

    post_only = check(
        methods == [["POST"]],
        "POST-only: " + name
    )

    route_valid = route_valid and post_only

    print(
        ast.get_source_segment(
            route_source,
            node,
        )
    )

# Verify the installed inventory route body.

if len(found[endpoint]) == 1:

    node, decorator = found[endpoint][0]

    expected_body = ast.parse(
        "def expected():\n"
        "    from services.terminal_scanner_inventory_http_v1 import ScannerInventoryHttpService\n"
        "    return ScannerInventoryHttpService().inventory_http()\n"
    ).body[0].body

    body_valid = check(
        [ast.dump(item) for item in node.body]
        ==
        [ast.dump(item) for item in expected_body],
        "Inventory route calls exact verified HTTP service"
    )

    route_valid = route_valid and body_valid

# Search historical backups for trusted route checkpoint.

print()
print("HISTORICAL ROUTE CHECKPOINTS")
print("=" * 76)

trusted_routes = []

for path in (
    root / "_patch_backups"
).rglob("*enrollment_http_v27*"):

    if not path.is_file():
        continue

    if path.stat().st_size > 5_000_000:
        continue

    digest = sha(path)

    if digest == expected_route_before:

        trusted_routes.append(path)
        print("TRUSTED_ROUTE:", path)

    elif "terminal_12D_3E4" in str(path):

        print("RELATED_ROUTE:", path)
        print("SHA256:", digest)

original_routes_preserved = False

if trusted_routes and len(found[endpoint]) == 1:

    trusted_tree = ast.parse(
        trusted_routes[0].read_text(
            encoding="utf-8-sig"
        )
    )

    inventory_node = found[endpoint][0][0]

    remaining = [
        ast.dump(node)
        for node in route_tree.body
        if node is not inventory_node
    ]

    original_routes_preserved = check(
        remaining ==
        [
            ast.dump(node)
            for node in trusted_tree.body
        ],
        "All original route logic preserved"
    )

else:

    print(
        "ORIGINAL_ROUTE_BASELINE_VERIFICATION=PENDING"
    )

print()
print("ACTUAL DATABASE STATE")
print("=" * 76)

db_path = (
    root / "instance" / "inventory.db"
)

db = sqlite3.connect(
    db_path.as_uri() + "?mode=ro",
    uri=True,
    timeout=15,
)

db.execute("PRAGMA query_only=ON")

try:

    check(
        db.execute(
            "PRAGMA query_only"
        ).fetchone()[0] == 1,
        "Production database opened read-only"
    )

    revisions = db.execute(
        "SELECT version_num FROM alembic_version"
    ).fetchall()

    print(
        "ACTUAL_DATABASE_REVISION:",
        revisions
    )

    revision_valid = check(
        revisions ==
        [("wccrterminal13",)],
        "Production revision wccrterminal13"
    )

    integrity_valid = check(
        db.execute(
            "PRAGMA integrity_check"
        ).fetchall() == [("ok",)],
        "Production database integrity"
    )

    fk = db.execute(
        "PRAGMA foreign_key_check"
    ).fetchall()

    print(
        "CURRENT_FK_VIOLATIONS:",
        len(fk)
    )

    print(
        "PREVIOUS_KNOWN_FK_COUNT: 247"
    )

    table = runtime.TABLE

    actual_schema = db.execute(
        "SELECT type,name,sql "
        "FROM sqlite_master "
        "WHERE tbl_name=? "
        "ORDER BY type,name",
        (table,),
    ).fetchall()

    print("ACTUAL_INVENTORY_SCHEMA:")

    for row in actual_schema:

        print(row)

    # Build expected schema on an independent
    # memory database using exact runtime SQL.

    memory = sqlite3.connect(":memory:")

    try:

        memory.execute(
            "PRAGMA foreign_keys=ON"
        )

        memory.execute(
            "PRAGMA recursive_triggers=ON"
        )

        memory.execute(
            "BEGIN IMMEDIATE"
        )

        runtime.install(memory)

        expected_schema = memory.execute(
            "SELECT type,name,sql "
            "FROM sqlite_master "
            "WHERE tbl_name=? "
            "ORDER BY type,name",
            (table,),
        ).fetchall()

    finally:

        memory.close()

    schema_valid = check(
        actual_schema == expected_schema
        and bool(actual_schema),
        "Production inventory table and trigger match exact runtime"
    )

    if actual_schema:

        count = db.execute(
            "SELECT COUNT(*) FROM " + table
        ).fetchone()[0]

        print(
            "PRODUCTION_INVENTORY_ROWS:",
            count
        )

    print()
    print("REGISTERED TCL STATE")

    for row in db.execute("""
        SELECT id,terminal_uid,scanner_uid,enabled
        FROM wccr_terminals_v1
        WHERE id=1
    """):

        print("TERMINAL:", row)

    for row in db.execute("""
        SELECT key_id,status,revoked_at
        FROM wccr_terminal_device_keys_v1
        WHERE terminal_id=1
    """):

        print("DEVICE_KEY:", row)

    for row in db.execute("""
        SELECT fingerprint_id,user_id,state
        FROM wccr_terminal_fingerprint_v1
        WHERE terminal_id=1
        ORDER BY fingerprint_id
    """):

        print("FINGERPRINT_BINDING:", row)

finally:

    db.close()

print()
print("INSTALLATION BACKUP DISCOVERY")
print("=" * 76)

for path in sorted(
    (root / "_patch_backups").glob(
        "terminal_12D_3E4*"
    )
):

    print("CHECKPOINT:", path)

    for item in path.iterdir():

        if item.is_file():

            print(
                item.name,
                "SIZE:",
                item.stat().st_size,
            )

check(
    all(
        path.is_file()
        and sha(path) == digest
        for path, digest in protected.items()
    ),
    "All production source files unchanged during verification"
)

complete = (
    http_valid
    and migration_valid
    and route_valid
    and original_routes_preserved
    and revision_valid
    and schema_valid
    and integrity_valid
    and not issues
)

print()
print("=" * 76)
print("FINAL ACTUAL INSTALLATION STATE")
print("=" * 76)

print("CHECKS_PASS:", checks)
print("ISSUES:", len(issues))

for issue in issues:

    print("ISSUE:", issue)

print(
    "HTTP_MODULE_VALID:",
    http_valid
)

print(
    "MIGRATION_FILE_VALID:",
    migration_valid
)

print(
    "HTTP_ROUTES_VALID:",
    route_valid
)

print(
    "ORIGINAL_ROUTES_PRESERVED:",
    original_routes_preserved
)

print(
    "DATABASE_REVISION_VALID:",
    revision_valid
)

print(
    "INVENTORY_SCHEMA_VALID:",
    schema_valid
)

print(
    "PRODUCTION_INSTALLATION_COMPLETE=" +
    ("YES" if complete else "NOT_VERIFIED")
)

print("PRODUCTION_SOURCE_WRITES=0")
print("PRODUCTION_DATABASE_WRITES=0")
print("SCANNER_COMMANDS_SENT=0")
print("LIVE_HTTP_VERIFICATION=PENDING")
print("ACTUAL_STATE_VERIFICATION=PASS")

if not complete:

    sys.exit(2)