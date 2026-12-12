import ast
import hashlib
import pathlib
import shutil
import sys
import types

root = pathlib.Path(sys.argv[1]).resolve()
work = pathlib.Path(sys.argv[2]).resolve()
services = root / "services"

target = services / "terminal_permission_registry_v1.py"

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

def load(source, name):
    module = types.ModuleType(name)

    exec(
        compile(source, name, "exec"),
        module.__dict__
    )

    return module

ok(target.is_file(), "Permission registry exists")
ok(sha(target) == expected, "Original registry checkpoint")

original_bytes = target.read_bytes()
original = original_bytes.decode("utf-8-sig")

marker = "WCCR_SCANNER_MAINTENANCE_PERMISSIONS_V1"

ok(marker not in original, "Patch not previously installed")

old = load(original, "original_registry")

protected = {
    path: sha(path)
    for path in services.rglob("*.py")
    if path != target
}

addition = """

# WCCR_SCANNER_MAINTENANCE_PERMISSIONS_V1

PERMISSION_GROUP["permissions"].extend([
    {
        "code": PREFIX + "delete_fingerprint",
        "name": "Delete Stored Fingerprint",
        "description": (
            "Authorize removal of a stored fingerprint "
            "that has no active employee binding."
        ),
    },
    {
        "code": PREFIX + "clear_scanner",
        "name": "Clear Scanner Memory",
        "description": (
            "Authorize complete scanner cleanup when "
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

candidate = original.rstrip() + "\n" + addition

ast.parse(candidate)

ok(True, "Candidate Python syntax")

new = load(candidate, "candidate_registry")

delete_code = old.PREFIX + "delete_fingerprint"
clear_code = old.PREFIX + "clear_scanner"

ok(
    new.PERMISSION_CODES - old.PERMISSION_CODES
    == {delete_code, clear_code},
    "Exactly two new permissions"
)

ok(
    old.PERMISSION_CODES.issubset(
        new.PERMISSION_CODES
    ),
    "All existing permissions preserved"
)

ok(
    new.PERMISSION_GROUP["permissions"][
        :len(old.PERMISSION_GROUP["permissions"])
    ] == old.PERMISSION_GROUP["permissions"],
    "Existing permission definitions unchanged"
)

ok(
    all(
        new.ACTION_REQUIREMENTS.get(action) == rights
        for action, rights
        in old.ACTION_REQUIREMENTS.items()
    ),
    "Existing authorization requirements unchanged"
)

ok(
    new.required_permissions(
        "maintenance_delete_one"
    ) == (delete_code,),
    "Dedicated single deletion permission"
)

ok(
    new.required_permissions(
        "maintenance_delete_all"
    ) == (clear_code,),
    "Dedicated full cleanup permission"
)

ok(
    new.required_permissions(
        "maintenance_delete_all"
    ) != new.required_permissions(
        "maintenance_delete_one"
    ),
    "Single deletion cannot authorize full cleanup"
)

ok(
    delete_code not in new.required_permissions(
        "recover"
    ),
    "Recovery permission remains independent"
)

ok(
    clear_code not in new.required_permissions(
        "enroll"
    ),
    "Enrollment cannot authorize full cleanup"
)

ok(
    new.required_permissions(
        "unknown_maintenance_action"
    ) is None,
    "Unknown action remains rejected"
)

codes = [
    item["code"]
    for item in new.PERMISSION_GROUP["permissions"]
]

ok(
    len(codes) == len(set(codes)),
    "No duplicate permission codes"
)

# Verify how the actual ERP registry imports
# the terminal permission group.

erp_registry = services / "erp_permission_registry.py"

ok(
    erp_registry.is_file(),
    "ERP permission registry exists"
)

erp_source = erp_registry.read_text(
    encoding="utf-8-sig"
)

ast.parse(erp_source)

ok(
    "terminal_permission_registry_v1" in erp_source,
    "ERP registry references terminal registry"
)

# Test the real ERP registry in an isolated
# module namespace using the candidate definitions.

sys.path.insert(0, str(root))

module_name = (
    "services.terminal_permission_registry_v1"
)

previous = sys.modules.get(module_name)

sys.modules[module_name] = new

try:

    erp = types.ModuleType(
        "services._wccr_test_erp_registry"
    )

    erp.__package__ = "services"
    erp.__file__ = str(erp_registry)

    exec(
        compile(
            erp_source,
            str(erp_registry),
            "exec"
        ),
        erp.__dict__
    )

    ok(
        delete_code in erp.ERP_PERMISSION_INDEX,
        "Single deletion registered in ERP"
    )

    ok(
        clear_code in erp.ERP_PERMISSION_INDEX,
        "Full cleanup registered in ERP"
    )

    ok(
        all(
            code in erp.ERP_PERMISSION_INDEX
            for code in old.PERMISSION_CODES
        ),
        "Existing ERP terminal permissions preserved"
    )

finally:

    if previous is None:
        sys.modules.pop(module_name, None)
    else:
        sys.modules[module_name] = previous

backup = work / (
    "terminal_permission_registry_v1.py.original"
)

staged = work / (
    "terminal_permission_registry_v1.py.candidate"
)

shutil.copy2(target, backup)

ok(
    sha(backup) == expected,
    "Original source backup verified"
)

staged.write_bytes(
    candidate.encode("utf-8")
)

ok(
    sha(target) == expected,
    "Production source unchanged during tests"
)

installed = False

try:

    installed = True

    shutil.copyfile(staged, target)

    ok(
        sha(target) == sha(staged),
        "Installed registry verified"
    )

    ast.parse(
        target.read_text(encoding="utf-8")
    )

    ok(True, "Installed Python syntax")

    ok(
        all(
            path.is_file()
            and sha(path) == digest
            for path, digest
            in protected.items()
        ),
        "All other service modules unchanged"
    )

except BaseException:

    if installed:

        shutil.copy2(backup, target)

        print(
            "ROLLBACK VERIFIED:",
            sha(target) == expected
        )

    raise

print("PROTECTED_SERVICE_FILES:", len(protected))
print("NEW_PERMISSION:", delete_code)
print("NEW_PERMISSION:", clear_code)
print("SHA256 BEFORE:", expected)
print("SHA256 AFTER:", sha(target))
print("BACKUP:", backup)
print("CORE_TESTS_PASS=" + str(checks))
print("PERMISSION_REGISTRY_INSTALLED=YES")
print("PERMISSION_GRANTS_CREATED=0")
print("PRODUCTION_DATABASE_WRITES=0")
print("SCANNER_COMMANDS_SENT=0")
print("LIVE_DELETE_ENABLED=NO")