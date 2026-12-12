import ast
import copy
import hashlib
import pathlib
import shutil
import sys
import types

root = pathlib.Path(sys.argv[1]).resolve()
work = pathlib.Path(sys.argv[2]).resolve()

sys.path.insert(0, str(root))

services = root / "services"

terminal = services / "terminal_permission_registry_v1.py"
erp = services / "erp_permission_registry.py"

expected = (
    "504E67100EF43A0201D0E4BC6D63566A4DBECB0185BEB0DBA77F51D529F79BD3"
)

checks = 0

def ok(value, message):
    global checks

    if not value:
        raise AssertionError(message)

    checks += 1
    print("PASS:", message, flush=True)

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()

def load(source, path, name):

    module = types.ModuleType(name)
    module.__file__ = str(path)
    module.__package__ = "services"

    exec(
        compile(source, str(path), "exec"),
        module.__dict__
    )

    return module

ok(terminal.is_file(), "Terminal registry exists")
ok(erp.is_file(), "ERP registry exists")

ok(
    sha(terminal) == expected,
    "Original terminal registry checkpoint"
)

originals = {
    terminal: terminal.read_bytes(),
    erp: erp.read_bytes(),
}

hashes = {
    path: sha(path)
    for path in originals
}

sources = {
    path: raw.decode("utf-8-sig")
    for path, raw in originals.items()
}

marker = "WCCR_SCANNER_MAINTENANCE_PERMISSIONS_V1"

ok(
    all(marker not in source
        for source in sources.values()),
    "Patch not previously installed"
)

old_terminal = load(
    sources[terminal],
    terminal,
    "services._terminal_original"
)

old_erp = load(
    sources[erp],
    erp,
    "services._erp_original"
)

prefix = old_terminal.PREFIX

delete_code = prefix + "delete_fingerprint"
clear_code = prefix + "clear_scanner"

new_codes = {delete_code, clear_code}

ok(
    not new_codes.intersection(
        old_terminal.PERMISSION_CODES
    ),
    "New terminal codes absent"
)

ok(
    not new_codes.intersection(
        old_erp.ERP_PERMISSION_INDEX
    ),
    "New ERP codes absent"
)

groups = [
    group
    for group in old_erp.ERP_PERMISSION_GROUPS
    if group.get("key") == "fingerprint_terminal"
]

ok(
    len(groups) == 1,
    "Unique ERP fingerprint terminal group"
)

old_group = groups[0]

ok(
    {
        item["code"]
        for item in old_group["permissions"]
    } == set(old_terminal.PERMISSION_CODES),
    "Existing terminal and ERP codes synchronized"
)

terminal_addition = """

# WCCR_SCANNER_MAINTENANCE_PERMISSIONS_V1

PERMISSION_GROUP["permissions"].extend([
    {
        "code": PREFIX + "delete_fingerprint",
        "name": "Delete Stored Fingerprint",
        "description": (
            "Authorize removal of a stored fingerprint "
            "without an active employee binding."
        ),
    },
    {
        "code": PREFIX + "clear_scanner",
        "name": "Clear Scanner Memory",
        "description": (
            "Authorize full scanner cleanup when "
            "no active employee fingerprints exist."
        ),
    },
])

PERMISSION_CODES = frozenset(
    item["code"]
    for item in PERMISSION_GROUP["permissions"]
)

ACTION_REQUIREMENTS.update({
    "maintenance_delete_one": (
        PREFIX + "delete_fingerprint",
    ),
    "maintenance_delete_all": (
        PREFIX + "clear_scanner",
    ),
})
"""

terminal_candidate = (
    sources[terminal].rstrip()
    + "\n"
    + terminal_addition
)

ast.parse(terminal_candidate)

new_terminal = load(
    terminal_candidate,
    terminal,
    "services._terminal_candidate"
)

ok(
    new_terminal.PERMISSION_CODES
    - old_terminal.PERMISSION_CODES
    == new_codes,
    "Exactly two new terminal permissions"
)

ok(
    new_terminal.required_permissions(
        "maintenance_delete_one"
    ) == (delete_code,),
    "Single deletion permission verified"
)

ok(
    new_terminal.required_permissions(
        "maintenance_delete_all"
    ) == (clear_code,),
    "Full cleanup permission verified"
)

ok(
    all(
        new_terminal.ACTION_REQUIREMENTS.get(action)
        == rights
        for action, rights
        in old_terminal.ACTION_REQUIREMENTS.items()
    ),
    "All existing action requirements preserved"
)

ok(
    new_terminal.required_permissions(
        "unknown_maintenance_action"
    ) is None,
    "Unknown action rejected"
)

# Preserve the actual ERP index representation.
# Locate the existing index assignment rather than
# assuming that it imports the terminal registry.

erp_tree = ast.parse(sources[erp])

index_nodes = []

for node in erp_tree.body:

    if isinstance(node, ast.Assign):

        if any(
            isinstance(target, ast.Name)
            and target.id == "ERP_PERMISSION_INDEX"
            for target in node.targets
        ):
            index_nodes.append(node)

    elif isinstance(node, ast.AnnAssign):

        if (
            isinstance(node.target, ast.Name)
            and node.target.id == "ERP_PERMISSION_INDEX"
        ):
            index_nodes.append(node)

ok(
    len(index_nodes) == 1,
    "Unique ERP permission index assignment"
)

index_node = index_nodes[0]

ok(
    index_node.value is not None,
    "ERP permission index initializer exists"
)

# Insert definitions before the index is built,
# so all subsequent derived indexes see them.

erp_addition = """
# WCCR_SCANNER_MAINTENANCE_PERMISSIONS_V1

from services.terminal_permission_registry_v1 import (
    PERMISSION_GROUP as _wccr_maintenance_group,
)

_wccr_erp_terminal_groups = [
    group
    for group in ERP_PERMISSION_GROUPS
    if group.get("key") == "fingerprint_terminal"
]

if len(_wccr_erp_terminal_groups) != 1:
    raise RuntimeError(
        "Invalid fingerprint terminal permission group"
    )

_wccr_erp_terminal_permissions = (
    _wccr_erp_terminal_groups[0]["permissions"]
)

_wccr_existing_terminal_codes = {
    item["code"]
    for item in _wccr_erp_terminal_permissions
}

for _wccr_permission in _wccr_maintenance_group["permissions"]:

    if _wccr_permission["code"] not in (
        _wccr_existing_terminal_codes
    ):

        _wccr_erp_terminal_permissions.append(
            dict(_wccr_permission)
        )

        _wccr_existing_terminal_codes.add(
            _wccr_permission["code"]
        )

"""

lines = sources[erp].splitlines(keepends=True)

position = index_node.lineno - 1

erp_candidate = (
    "".join(lines[:position])
    + erp_addition
    + "\n"
    + "".join(lines[position:])
)

ast.parse(erp_candidate)

ok(True, "Both candidate sources compile")

module_name = "services.terminal_permission_registry_v1"

previous = sys.modules.get(module_name)

sys.modules[module_name] = new_terminal

try:

    new_erp = load(
        erp_candidate,
        erp,
        "services._erp_candidate"
    )

finally:

    if previous is None:
        sys.modules.pop(module_name, None)
    else:
        sys.modules[module_name] = previous

ok(
    set(new_erp.ERP_PERMISSION_INDEX)
    - set(old_erp.ERP_PERMISSION_INDEX)
    == new_codes,
    "Exactly two new ERP permissions"
)

ok(
    all(
        new_erp.ERP_PERMISSION_INDEX.get(code)
        == value
        for code, value
        in old_erp.ERP_PERMISSION_INDEX.items()
    ),
    "All original ERP index entries preserved"
)

expected_groups = copy.deepcopy(
    old_erp.ERP_PERMISSION_GROUPS
)

expected_group = next(
    group
    for group in expected_groups
    if group.get("key") == "fingerprint_terminal"
)

expected_group["permissions"].extend(
    copy.deepcopy(item)
    for item in new_terminal.PERMISSION_GROUP["permissions"]
    if item["code"] in new_codes
)

ok(
    new_erp.ERP_PERMISSION_GROUPS == expected_groups,
    "All unrelated ERP permission groups unchanged"
)

ok(
    new_terminal.PERMISSION_CODES.issubset(
        new_erp.ERP_PERMISSION_INDEX
    ),
    "Terminal and ERP registries synchronized"
)

ok(
    delete_code not in
    new_terminal.required_permissions("recover"),
    "Recovery cannot authorize deletion"
)

ok(
    clear_code not in
    new_terminal.required_permissions("enroll"),
    "Enrollment cannot authorize full cleanup"
)

ok(
    new_terminal.required_permissions(
        "maintenance_delete_one"
    ) != new_terminal.required_permissions(
        "maintenance_delete_all"
    ),
    "Single and full cleanup rights independent"
)

protected = {
    path: sha(path)
    for path in services.rglob("*.py")
    if path not in originals
}

candidates = {
    terminal: terminal_candidate,
    erp: erp_candidate,
}

backups = {}
staged = {}

for path, candidate in candidates.items():

    backup = work / (path.name + ".original")
    stage = work / (path.name + ".candidate")

    shutil.copy2(path, backup)

    ok(
        sha(backup) == hashes[path],
        "Backup verified: " + path.name
    )

    stage.write_bytes(
        candidate.encode("utf-8")
    )

    backups[path] = backup
    staged[path] = stage

ok(
    all(
        sha(path) == digest
        for path, digest in hashes.items()
    ),
    "Both production sources unchanged during tests"
)

installed = []

try:

    for path in (terminal, erp):

        installed.append(path)

        shutil.copyfile(staged[path], path)

        ok(
            sha(path) == sha(staged[path]),
            "Installed source verified: " + path.name
        )

        ast.parse(
            path.read_text(encoding="utf-8")
        )

    ok(
        all(
            path.is_file()
            and sha(path) == digest
            for path, digest in protected.items()
        ),
        "All other service modules unchanged"
    )

except BaseException:

    for path in reversed(installed):

        shutil.copy2(backups[path], path)

        print(
            "ROLLBACK:",
            path.name,
            sha(path) == hashes[path],
            flush=True
        )

    raise

for path in (terminal, erp):

    print("FILE:", path)
    print("SHA256 BEFORE:", hashes[path])
    print("SHA256 AFTER:", sha(path))
    print("BACKUP:", backups[path])

print("PROTECTED_SERVICE_FILES:", len(protected))
print("NEW_PERMISSION:", delete_code)
print("NEW_PERMISSION:", clear_code)
print("CORE_TESTS_PASS=" + str(checks))
print("PERMISSION_REGISTRY_INSTALLED=YES")
print("ERP_PERMISSION_INDEX_VERIFIED=YES")
print("PERMISSION_GRANTS_CREATED=0")
print("PRODUCTION_DATABASE_WRITES=0")
print("SCANNER_COMMANDS_SENT=0")
print("LIVE_DELETE_ENABLED=NO")