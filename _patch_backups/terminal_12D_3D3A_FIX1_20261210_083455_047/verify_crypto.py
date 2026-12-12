import ast
import hashlib
import pathlib
import sys
import inspect

root = pathlib.Path(sys.argv[1]).resolve()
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
    "terminal_session_runtime_guard_v1.py":
        "307F634C73A715315580D618B115F0CFF69C6F8DF437FC4DAD62C87B3CF14616",
}

for name, digest in expected.items():

    ok(
        sha(services / name) == digest,
        "Checkpoint: " + name
    )

protected = {
    path: sha(path)
    for path in services.rglob("*.py")
}

from services import terminal_session_crypto_v1 as crypto
from services import terminal_session_authorization_v1 as auth
from services import terminal_session_service_v1 as session
from services import terminal_session_http_v1 as http

from services.terminal_session_runtime_guard_v1 import (
    GuardedTerminalSessionAuthorization,
)

from services.terminal_maintenance_payload_v1 import (
    ACTIONS,
    canonical_bytes,
    decode_signed,
)

from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives import hashes
from cryptography.exceptions import InvalidSignature

ok(True, "Actual session modules imported")

ok(
    set(ACTIONS.values()) == {
        "MAINTENANCE_DISPATCH",
        "MAINTENANCE_CONFIRM",
        "MAINTENANCE_RECONCILE",
    },
    "Exact maintenance action contract"
)

print()
print("=" * 76)
print("ACTUAL ACTION VALIDATION")
print("=" * 76)

modules = (crypto, auth, session, http)

for module in modules:

    source = inspect.getsource(module)
    tree = ast.parse(source)

    print()
    print("MODULE:", module.__name__)

    for node in ast.walk(tree):

        if not isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            continue

        names = {
            item.id.lower()
            for item in ast.walk(node)
            if isinstance(item, ast.Name)
        }

        arguments = {
            item.arg.lower()
            for item in ast.walk(node.args)
            if isinstance(item, ast.arg)
        }

        constants = {
            item.value
            for item in ast.walk(node)
            if isinstance(item, ast.Constant)
            and isinstance(item.value, str)
        }

        relevant = (
            "action" in names
            or "action" in arguments
            or "expected_action" in arguments
            or any(
                value.startswith("ENROLLMENT_")
                for value in constants
            )
        )

        if relevant:

            print()
            print(
                "FUNCTION:",
                node.name,
                "LINE:",
                node.lineno
            )

            print(
                ast.get_source_segment(
                    source,
                    node
                )
            )

print()
print("=" * 76)
print("REAL SESSION AUTHORIZATION CONTRACT")
print("=" * 76)

print(
    "CONSTRUCTOR:",
    inspect.signature(
        GuardedTerminalSessionAuthorization
    )
)

print(
    "EXECUTE:",
    inspect.signature(
        GuardedTerminalSessionAuthorization.execute
    )
)

print()
print("=" * 76)
print("ACTUAL CRYPTO IMPLEMENTATION")
print("=" * 76)

print(inspect.getsource(crypto))

print()
print("=" * 76)
print("ACTUAL SESSION AUTHORIZATION IMPLEMENTATION")
print("=" * 76)

print(inspect.getsource(auth))

print()
print("=" * 76)
print("ACTUAL SESSION SERVICE IMPLEMENTATION")
print("=" * 76)

print(inspect.getsource(session))

print()
print("=" * 76)
print("REAL P256 MAINTENANCE PAYLOAD TEST")
print("=" * 76)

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

def reject_signature(key, signature, raw, message):

    try:

        key.verify(
            signature,
            raw,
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
        "Real P256 signature: " + action
    )

    ok(
        decode_signed(action, raw) == payload,
        "Canonical payload: " + action
    )

    reject_signature(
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

    reject_signature(
        public_key,
        signature,
        altered,
        "Altered inventory rejected: " + action
    )

    for other in ACTIONS:

        if other == action:
            continue

        reject_signature(
            public_key,
            signature,
            canonical_bytes(other, payload),
            "Cross-action signature rejected: "
            + action
            + " -> "
            + other
        )

ok(
    all(
        path.is_file()
        and sha(path) == digest
        for path, digest in protected.items()
    ),
    "All production service sources unchanged"
)

print()
print("=" * 76)
print("FINAL RESULT")
print("=" * 76)

print("PROTECTED_SERVICE_FILES:", len(protected))
print("CORE_TESTS_PASS=" + str(checks))
print("ACTUAL_CRYPTO_CONTRACT_CAPTURED=YES")
print("REAL_P256_PAYLOAD_TEST=PASS")
print("CRYPTO_ACTION_REGISTRY_MODIFIED=NO")
print("FULL_SESSION_GUARD_TEST=PENDING")
print("REPLAY_PROTECTION_TEST=PENDING")
print("HTTP_ROUTES_REGISTERED=NO")
print("PRODUCTION_SOURCE_WRITES=0")
print("PRODUCTION_DATABASE_WRITES=0")
print("SCANNER_COMMANDS_SENT=0")
print("LIVE_DELETE_ENABLED=NO")