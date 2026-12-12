import ast
import difflib
import hashlib
import pathlib
import sqlite3
import sys

root = pathlib.Path(sys.argv[1]).resolve()
previous = pathlib.Path(sys.argv[2]).resolve()
runner = pathlib.Path(sys.argv[3]).resolve()
work = runner.parent

def ok(value, label):

    if not value:
        raise AssertionError(label)

    print("PASS:", label, flush=True)

def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()

expected = (
    "3F7C674B5D830FB48B055D946F263B1ED67710C90D2CB0937EE305BC400239F9"
)

route = (
    root / "mobile_api" /
    "enrollment_http_v27.py"
)

http_target = (
    root / "services" /
    "terminal_scanner_inventory_http_v1.py"
)

migration_target = (
    root / "migrations" / "versions" /
    "wccrterminal13_scanner_inventory.py"
)

ok(
    previous.is_file(),
    "Previous production installer exists"
)

ok(
    route.is_file(),
    "Current production route exists"
)

ok(
    not http_target.exists(),
    "Inventory HTTP module not installed"
)

ok(
    not migration_target.exists(),
    "Inventory migration file not installed"
)

db_path = (
    root / "instance" / "inventory.db"
)

db = sqlite3.connect(
    db_path.as_uri() + "?mode=ro",
    uri=True,
    timeout=15,
)

try:

    db.execute("PRAGMA query_only=ON")

    ok(
        db.execute(
            "SELECT version_num FROM alembic_version"
        ).fetchall() == [("wccrterminal12",)],
        "Production revision remains wccrterminal12"
    )

    ok(
        db.execute(
            "SELECT COUNT(*) FROM sqlite_master "
            "WHERE name=?",
            (
                "wccr_terminal_scanner_inventory_v1",
            ),
        ).fetchone()[0] == 0,
        "Inventory table not installed"
    )

    ok(
        db.execute(
            "PRAGMA integrity_check"
        ).fetchall() == [("ok",)],
        "Production database integrity verified"
    )

finally:

    db.close()

current_hash = sha(route)

print("EXPECTED_ROUTE_SHA256:", expected)
print("CURRENT_ROUTE_SHA256:", current_hash)

current_bytes = route.read_bytes()

current_source = current_bytes.decode(
    "utf-8-sig"
)

current_tree = ast.parse(
    current_source
)

compile(
    current_source,
    str(route),
    "exec",
)

ok(
    True,
    "Current route syntax verified"
)

current_backup = (
    work / "enrollment_http_v27.py.current"
)

current_backup.write_bytes(
    current_bytes
)

ok(
    sha(current_backup) == current_hash,
    "Current production route backup verified"
)

# Locate an exact historical checkpoint.
# Never accept a different hash as a trusted baseline.

backups = root / "_patch_backups"

matches = []
nearby = []
scanned = 0

for path in backups.rglob(
    "*enrollment_http_v27*"
):

    if not path.is_file():
        continue

    if path.stat().st_size > 5_000_000:
        continue

    scanned += 1

    digest = sha(path)

    if digest == expected:

        matches.append(path)

    elif (
        "terminal_12D_3D4" in str(path)
        or "terminal_12D_3E" in str(path)
    ):

        nearby.append(
            (str(path), digest)
        )

print("ROUTE_BACKUPS_SCANNED:", scanned)
print("EXACT_CHECKPOINT_MATCHES:", len(matches))

for path in matches:

    print("TRUSTED_CHECKPOINT:", path)

for path, digest in nearby:

    print("RELATED_BACKUP:", path)
    print("SHA256:", digest)

if current_hash == expected:

    print("CHECKPOINT_STATUS=EXACT_MATCH")

elif matches:

    trusted = matches[0]

    trusted_source = trusted.read_text(
        encoding="utf-8-sig"
    )

    trusted_tree = ast.parse(
        trusted_source
    )

    same_ast = (
        ast.dump(
            current_tree,
            include_attributes=False,
        )
        ==
        ast.dump(
            trusted_tree,
            include_attributes=False,
        )
    )

    diff = "".join(
        difflib.unified_diff(
            trusted_source.splitlines(
                keepends=True
            ),
            current_source.splitlines(
                keepends=True
            ),
            fromfile="VERIFIED_CHECKPOINT",
            tofile="CURRENT_PRODUCTION",
            n=5,
        )
    )

    print()
    print("ROUTE SOURCE DIFF")
    print("=" * 76)
    print(diff or "No textual differences")

    (
        work / "route_checkpoint_diff.txt"
    ).write_text(
        diff,
        encoding="utf-8",
    )

    if not same_ast:

        print("CHECKPOINT_STATUS=LOGIC_CHANGED")
        print("AUTOMATIC_INSTALLATION_BLOCKED=YES")

        raise RuntimeError(
            "Production route logic differs from "
            "verified checkpoint. Review DIFF."
        )

    ok(
        same_ast,
        "Complete production route AST unchanged"
    )

    print(
        "CHECKPOINT_STATUS=FORMAT_ONLY_CHANGE"
    )

else:

    print(
        "CHECKPOINT_STATUS=TRUSTED_BASELINE_NOT_FOUND"
    )

    print()
    print("CURRENT TERMINAL ROUTE CONTRACT")
    print("=" * 76)

    for node in current_tree.body:

        if not isinstance(
            node,
            ast.FunctionDef
        ):
            continue

        if (
            "terminal" not in node.name.lower()
            and "maintenance" not in node.name.lower()
        ):
            continue

        print()
        print(
            ast.get_source_segment(
                current_source,
                node,
            )
        )

    print("AUTOMATIC_INSTALLATION_BLOCKED=YES")

    raise RuntimeError(
        "Exact historical checkpoint not found. "
        "Cannot safely authorize changed route."
    )

# Verify all existing maintenance routes remain present.

required_routes = {
    "/api/mobile/v2/terminal/maintenance/dispatch",
    "/api/mobile/v2/terminal/maintenance/confirm",
    "/api/mobile/v2/terminal/maintenance/reconcile",
}

found_routes = {}

for node in current_tree.body:

    if not isinstance(
        node,
        ast.FunctionDef
    ):
        continue

    for decorator in node.decorator_list:

        if not isinstance(
            decorator,
            ast.Call
        ):
            continue

        for argument in decorator.args:

            if not isinstance(
                argument,
                ast.Constant
            ):
                continue

            if argument.value not in required_routes:
                continue

            methods = [
                ast.literal_eval(keyword.value)
                for keyword in decorator.keywords
                if keyword.arg == "methods"
            ]

            ok(
                methods == [["POST"]],
                "POST-only route: " + argument.value
            )

            if argument.value in found_routes:

                raise RuntimeError(
                    "Duplicate maintenance route"
                )

            found_routes[
                argument.value
            ] = node.name

ok(
    set(found_routes) == required_routes,
    "All three maintenance routes preserved"
)

ok(
    "/api/mobile/v2/terminal/inventory/snapshot"
    not in current_source,
    "Inventory endpoint not previously installed"
)

# Reuse the complete previous installer.
# Replace only the reconciled route hash.

installer_hash = sha(previous)

installer_source = previous.read_text(
    encoding="utf-8-sig"
)

installer_tree = ast.parse(
    installer_source
)

hash_nodes = [
    node
    for node in ast.walk(installer_tree)
    if isinstance(node, ast.Constant)
    and node.value == expected
]

ok(
    len(hash_nodes) == 1,
    "Unique original route checkpoint in installer"
)

ok(
    installer_source.count(expected) == 1,
    "Unique checkpoint replacement boundary"
)

fixed = installer_source.replace(
    expected,
    current_hash,
    1,
)

ast.parse(fixed)

compile(
    fixed,
    str(runner),
    "exec",
)

ok(
    fixed.replace(
        current_hash,
        expected,
        1,
    ) == installer_source,
    "All original installation logic preserved"
)

ok(
    sha(previous) == installer_hash,
    "Original installer unchanged"
)

ok(
    sha(route) == current_hash,
    "Production route unchanged during reconciliation"
)

runner.write_bytes(
    fixed.encode("utf-8")
)

print("FIXED_INSTALLER_SHA256:", sha(runner))
print("RECONCILED_ROUTE_SHA256:", current_hash)
print("CHECKPOINT_RECONCILIATION=PASS")
print("SAFE_INSTALLER_PREPARED=YES")
print("PREFLIGHT_PRODUCTION_WRITES=0")