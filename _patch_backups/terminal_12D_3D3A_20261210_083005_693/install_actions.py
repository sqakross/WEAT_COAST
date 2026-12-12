import ast
import hashlib
import pathlib
import shutil
import sys
import types

root = pathlib.Path(sys.argv[1]).resolve()
work = pathlib.Path(sys.argv[2]).resolve()
services = root / "services"

sys.path.insert(0, str(root))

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

expected = {
    "terminal_session_crypto_v1.py":
        "8B11A1274AAA44D95283DA806E1F3138FCBBA89F7CAD076651622E0D2BA05287",
    "terminal_maintenance_http_v1.py":
        "F48EBE56B9CF63042DEE766C5FDDB853641A3D82327702531BA5B8F15041E3C3",
    "terminal_maintenance_payload_v1.py":
        "D5326D45B3D58BBD9746056014500250DF7BDA85E06A80C2A07B289E6FA3EE61",
    "terminal_maintenance_admin_v1.py":
        "64BA3D8EA66E2DCC9CEB84B1EDDB2FA376F9C9927CF1210A1C4040D860AA3248",
    "terminal_enrollment_http_v2.py":
        "1D131F97AD7F1F82F25F29F53F2350C02CD217EF54318401AD6815D84B6FE512",
}

for name, digest in expected.items():
    ok(
        sha(services / name) == digest,
        "Checkpoint: " + name
    )

target = services / "terminal_session_crypto_v1.py"

original = target.read_text(
    encoding="utf-8-sig"
)

marker = "WCCR_MAINTENANCE_CRYPTO_ACTIONS_V1"

ok(
    marker not in original,
    "Patch not previously installed"
)

protected = {
    path: sha(path)
    for path in services.rglob("*.py")
    if path != target
}

from services.terminal_maintenance_payload_v1 import ACTIONS

new_actions = frozenset(ACTIONS.values())

ok(
    new_actions == frozenset((
        "MAINTENANCE_DISPATCH",
        "MAINTENANCE_CONFIRM",
        "MAINTENANCE_RECONCILE",
    )),
    "Exact maintenance action contract"
)

def load(source, name):

    module = types.ModuleType(name)
    module.__package__ = "services"
    module.__file__ = str(target)

    previous = sys.modules.get(name)
    sys.modules[name] = module

    try:
        exec(
            compile(source, str(target), "exec"),
            module.__dict__
        )
    finally:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous

    return module

old = load(
    original,
    "services._crypto_original"
)

enrollment_actions = {
    "ENROLLMENT_GET",
    "ENROLLMENT_CONFIRM",
    "ENROLLMENT_RECOVERY",
}

registries = []

for name, value in vars(old).items():

    if type(value) not in (
        set, frozenset, tuple, list
    ):
        continue

    if not all(
        type(item) is str
        for item in value
    ):
        continue

    if enrollment_actions.issubset(
        set(value)
    ):
        registries.append(name)

print("ACTION_REGISTRIES:", registries)

ok(
    len(registries) == 1,
    "Unique existing cryptographic action registry"
)

registry = registries[0]

old_value = getattr(old, registry)

ok(
    not new_actions.intersection(old_value),
    "New actions absent from original registry"
)

tree = ast.parse(original)

assignments = []

for node in tree.body:

    if isinstance(node, ast.Assign):

        if any(
            isinstance(item, ast.Name)
            and item.id == registry
            for item in node.targets
        ):
            assignments.append(node)

    elif isinstance(node, ast.AnnAssign):

        if (
            isinstance(node.target, ast.Name)
            and node.target.id == registry
        ):
            assignments.append(node)

ok(
    len(assignments) == 1,
    "Unique action registry definition"
)

node = assignments[0]

ok(
    node.end_lineno is not None,
    "Registry source position verified"
)

extra = tuple(sorted(new_actions))

if type(old_value) is frozenset:

    expression = (
        registry
        + " = "
        + registry
        + " | frozenset("
        + repr(extra)
        + ")"
    )

elif type(old_value) is set:

    expression = (
        registry
        + " = "
        + registry
        + " | set("
        + repr(extra)
        + ")"
    )

elif type(old_value) is tuple:

    expression = (
        registry
        + " = "
        + registry
        + " + "
        + repr(extra)
    )

else:

    expression = (
        registry
        + " = "
        + registry
        + " + "
        + repr(list(extra))
    )

addition = (
    "\n# "
    + marker
    + "\n"
    + expression
    + "\n"
)

lines = original.splitlines(
    keepends=True
)

position = node.end_lineno

candidate = (
    "".join(lines[:position])
    + addition
    + "".join(lines[position:])
)

ast.parse(candidate)

ok(True, "Candidate Python syntax")

new = load(
    candidate,
    "services._crypto_candidate"
)

new_value = getattr(new, registry)

ok(
    type(new_value) is type(old_value),
    "Original registry type preserved"
)

ok(
    set(new_value) - set(old_value)
    == new_actions,
    "Exactly three new cryptographic actions"
)

ok(
    set(old_value).issubset(new_value),
    "Every existing cryptographic action preserved"
)

ok(
    len(new_value)
    == len(set(new_value)),
    "No duplicate action definitions"
)

ok(
    enrollment_actions.issubset(new_value),
    "Existing enrollment actions preserved"
)

ok(
    "MAINTENANCE_DELETE" not in new_value,
    "Unapproved maintenance action absent"
)

ok(
    "MAINTENANCE_CLEAR_ALL" not in new_value,
    "Direct clear command absent"
)

# Verify that no existing function or class
# implementation has been changed.

def definitions(source):

    return [
        ast.dump(node, include_attributes=False)
        for node in ast.parse(source).body
        if isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
            )
        )
    ]

ok(
    definitions(original)
    == definitions(candidate),
    "All cryptographic implementations unchanged"
)

# Verify actual ECDSA P-256 support using
# the installed cryptography package.

from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives import hashes
from cryptography.exceptions import InvalidSignature

from services.terminal_maintenance_payload_v1 import (
    canonical_bytes,
    decode_signed,
)

private_key = ec.generate_private_key(
    ec.SECP256R1()
)

public_key = private_key.public_key()

wrong_key = ec.generate_private_key(
    ec.SECP256R1()
).public_key()

payload = {
    "approval_id": "a" * 64,
    "physical_inventory": [1,2,3],
}

def rejected_signature(key, signature, data, message):

    try:

        key.verify(
            signature,
            data,
            ec.ECDSA(hashes.SHA256())
        )

    except InvalidSignature:

        ok(True, message)
        return

    raise AssertionError(message)

for action in ACTIONS:

    raw = canonical_bytes(
        action,
        payload
    )

    signature = private_key.sign(
        raw,
        ec.ECDSA(hashes.SHA256())
    )

    public_key.verify(
        signature,
        raw,
        ec.ECDSA(hashes.SHA256())
    )

    ok(
        True,
        "Real P-256 signature: " + action
    )

    ok(
        decode_signed(action, raw)
        == payload,
        "Signed payload decoded: " + action
    )

    rejected_signature(
        wrong_key,
        signature,
        raw,
        "Wrong key rejected: " + action
    )

    altered = canonical_bytes(
        action,
        {
            "approval_id": "a" * 64,
            "physical_inventory": [1,2],
        }
    )

    rejected_signature(
        public_key,
        signature,
        altered,
        "Modified inventory rejected: " + action
    )

    for other_action in ACTIONS:

        if other_action == action:
            continue

        rejected_signature(
            public_key,
            signature,
            canonical_bytes(
                other_action,
                payload
            ),
            "Cross-action signature rejected: "
            + action
            + " -> "
            + other_action
        )

ok(
    all(
        sha(path) == digest
        for path,digest in protected.items()
    ),
    "All other service sources unchanged"
)

backup = work / (
    target.name + ".original"
)

staged = work / (
    target.name + ".candidate"
)

shutil.copy2(target, backup)

ok(
    sha(backup) == expected[target.name],
    "Original crypto backup verified"
)

staged.write_bytes(
    candidate.encode("utf-8")
)

ok(
    sha(target) == expected[target.name],
    "Production crypto source unchanged before install"
)

installed = False

try:

    installed = True

    shutil.copyfile(staged, target)

    ok(
        sha(target) == sha(staged),
        "Installed crypto registry verified"
    )

    installed_module = load(
        target.read_text(encoding="utf-8"),
        "services._crypto_installed"
    )

    ok(
        getattr(installed_module, registry)
        == new_value,
        "Installed action registry verified"
    )

    ok(
        all(
            sha(path) == digest
            for path,digest in protected.items()
        ),
        "All original service modules preserved"
    )

except BaseException:

    if installed:

        shutil.copy2(backup, target)

        print(
            "ROLLBACK VERIFIED:",
            sha(target) == expected[target.name]
        )

    raise

print("REGISTRY:", registry)
print("ORIGINAL_ACTIONS:", sorted(old_value))
print("NEW_ACTIONS:", sorted(new_actions))
print("SHA256 BEFORE:", expected[target.name])
print("SHA256 AFTER:", sha(target))
print("BACKUP:", backup)
print("PROTECTED_SERVICE_FILES:", len(protected))
print("CORE_TESTS_PASS=" + str(checks))
print("CRYPTO_ACTION_REGISTRY_INSTALLED=YES")
print("REAL_P256_PAYLOAD_TEST=PASS")
print("FULL_SESSION_GUARD_TEST=PENDING")
print("REPLAY_PROTECTION_TEST=PENDING")
print("HTTP_ROUTES_REGISTERED=NO")
print("PRODUCTION_DATABASE_WRITES=0")
print("SCANNER_COMMANDS_SENT=0")
print("LIVE_DELETE_ENABLED=NO")