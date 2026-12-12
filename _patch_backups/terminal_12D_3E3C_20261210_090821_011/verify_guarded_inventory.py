import ast
import hashlib
import pathlib
import sys

root = pathlib.Path(sys.argv[1]).resolve()
work = pathlib.Path(sys.argv[2]).resolve()

sys.path.insert(0, str(root))

def require(value, label):
    if not value:
        raise AssertionError(label)
    print("PASS:", label, flush=True)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()

services = root / "services"

candidate = (
    root / "_patch_backups" /
    "terminal_12D_3E3A_FIX1_20261210_090212_627" /
    "terminal_scanner_inventory_http_v1.py"
)

expected = {
    candidate:
        "B0D46CD99F864AE322A8641E81BBCF26E8FE5429621976061299A19C3D98B390",

    services / "terminal_scanner_inventory_runtime_v1.py":
        "839D5A7E373D942068EDDD3B232C9750451F41CD1A92CB5878913597998853C1",

    services / "terminal_session_authorization_v1.py":
        "C14BA5F126773EFB465DF8F34819BE0B9807CDB582D0CD6EDA5A16105C77B712",

    services / "terminal_session_runtime_guard_v1.py":
        "307F634C73A715315580D618B115F0CFF69C6F8DF437FC4DAD62C87B3CF14616",

    services / "terminal_maintenance_http_v1.py":
        "0C3D75D75227136B2EB246FA644E9AA5BD45BDD11E83F52599430A15FCDF3AE8",
}

for path, digest in expected.items():
    require(
        sha(path) == digest,
        "Checkpoint: " + path.name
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

# The previous successful integration runner contains
# the real guarded challenge/session test fixture.
# Locate it without requesting another source export.

backup = (
    root / "_patch_backups" /
    "terminal_12D_3D3C_FIX3_20261210_084738_920"
)

require(
    backup.is_dir(),
    "Previous successful integration checkpoint exists"
)

candidates = []

for path in backup.rglob("*.py"):

    source = path.read_text(
        encoding="utf-8-sig"
    )

    try:
        tree = ast.parse(source)
    except SyntaxError:
        continue

    calls = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
    }

    if {
        "challenge",
        "complete",
        "backup",
        "execute",
        "sign",
    }.issubset(calls):

        candidates.append(
            (path, source, tree)
        )

print(
    "DIRECT_INTEGRATION_RUNNERS:",
    [str(item[0]) for item in candidates]
)

# Do not execute an unknown historical installer.
# Only a self-contained, read-only integration
# runner may be reused as a fixture.

require(
    len(candidates) == 1,
    "Unique previous guarded integration runner"
)

fixture_path, fixture_source, fixture_tree = candidates[0]

print("FIXTURE_PATH:", fixture_path)
print("FIXTURE_SHA256:", sha(fixture_path))

# Report the precise fixture contract for review.
# No historical installation code is executed.

print()
print("GUARDED_FIXTURE_CONTRACT")
print("=" * 76)

for node in fixture_tree.body:

    if isinstance(
        node,
        (ast.FunctionDef, ast.ClassDef)
    ):

        print(
            "DEFINITION:",
            node.name,
            "LINES:",
            node.lineno,
            node.end_lineno,
        )

    elif isinstance(node, ast.Assign):

        names = [
            target.id
            for target in node.targets
            if isinstance(target, ast.Name)
        ]

        if names:

            print(
                "ASSIGNMENT:",
                ",".join(names),
                "LINE:",
                node.lineno,
            )

print()
print("PREVIOUS INTEGRATION FIXTURE SOURCE")
print("=" * 76)
print(fixture_source)

require(
    all(
        sha(path) == digest
        for path, digest in protected.items()
    ),
    "All protected production sources unchanged"
)

print()
print("FIXTURE_CONTRACT_READY=YES")
print("FULL_GUARDED_SESSION_TEST=PENDING")
print("PRODUCTION_DATABASE_WRITES=0")
print("PRODUCTION_SOURCE_WRITES=0")
print("SCANNER_COMMANDS_SENT=0")
print("PRODUCTION_MIGRATION_APPLIED=NO")
print("HTTP_ROUTE_INSTALLED=NO")