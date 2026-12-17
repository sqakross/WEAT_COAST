import ast
import hashlib
import importlib.util
import inspect
import sys

from pathlib import Path


root = Path(sys.argv[1]).resolve()
candidate = Path(sys.argv[2]).resolve()
previous_test = Path(sys.argv[3]).resolve()

sys.path.insert(0, str(root))


def check(condition, label):

    if not condition:
        raise AssertionError(label)

    print("PASS:", label)


def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()


protected_names = (
    "terminal_admin_http_v1.py",
    "terminal_admin_session_binding_v1.py",
    "terminal_admin_employee_catalog_v1.py",
    "terminal_admin_employee_operations_v1.py",
    "terminal_admin_scanner_safety_v1.py",
    "terminal_session_runtime_guard_v1.py",
    "terminal_session_authorization_v1.py",
    "terminal_employee_delete_intent_v1.py",
    "terminal_employee_delete_router_v1.py",
    "terminal_admin_replacement_continuation_v1.py",
)

protected = {
    root / "services" / name:
        sha(root / "services" / name)
    for name in protected_names
}

check(
    sha(candidate)
    == "5C7896E7EBD7C91FF82A4C6756E6E43AB5426399256133058C99604EEFE91695",
    "Exact staged HTTP candidate",
)

source = candidate.read_text(
    encoding="utf-8-sig"
)

ast.parse(source)

qualified = "services.terminal_admin_http_v1"

spec = importlib.util.spec_from_file_location(
    qualified,
    candidate,
)

module = importlib.util.module_from_spec(spec)

sys.modules[qualified] = module

spec.loader.exec_module(module)

check(
    Path(module.__file__).resolve() == candidate,
    "Actual staged HTTP module loaded",
)

check(
    len(module.ACTIONS) == 7,
    "Seven signed actions available",
)

check(
    set(module.ACTIONS)
    == set(module.PATHS)
    == set(module.PAYLOAD_FIELDS),
    "Complete protocol registry",
)

# Use the native subclass so inherited begin,
# complete and close run through the final API.

original_class = module.AdminHttpService

native_class = module.NativeAdminHttpService

check(
    issubclass(native_class, original_class),
    "Native service preserves legacy service",
)

test_source = previous_test.read_text(
    encoding="utf-8-sig"
)

ast.parse(test_source)

check(
    "WCCR_CANDIDATE" in test_source,
    "Previous candidate injection contract",
)

check(
    "AdminHttpService" in test_source,
    "Previous HTTP service test contract",
)

# Keep the actual candidate source unchanged.
# Only select its native subclass in the test.

test_source = test_source.replace(
    "admin.AdminHttpService(",
    "admin.NativeAdminHttpService(",
)

check(
    "admin.NativeAdminHttpService(" in test_source,
    "Regression targets final native service",
)

check(
    "sqlite3" in test_source
    and ":memory:" in test_source,
    "Previous isolated SQLite fixture",
)

test_tree = ast.parse(test_source)

print("=" * 76)
print("CORE 1: PREVIOUS REAL ECDSA REGRESSION")
print("=" * 76)

saved_argv = sys.argv[:]

try:

    sys.argv = [
        str(previous_test),
        str(root),
    ]

    exec(
        compile(
            test_tree,
            str(previous_test),
            "exec",
        ),
        {
            "__name__": "__main__",
            "__file__": str(previous_test),
            "WCCR_CANDIDATE": module,
        },
    )

finally:

    sys.argv = saved_argv

print("PASS: Previous ECDSA regression completed")

print("=" * 76)
print("CORE 2: NATIVE PROTOCOL COMPATIBILITY")
print("=" * 76)

service = native_class(
    account_active=lambda connection, uid: False,
)

token = "a" * 64

for action in module.ACTIONS:

    method = getattr(
        service,
        action.split(".", 1)[1] + "_http",
    )

    check(
        len(inspect.signature(method).parameters) == 0,
        "HTTP wrapper: " + action,
    )

payloads = {
    "admin.catalog": {
        "session_token": token,
    },
    "admin.register": {
        "session_token": token,
        "user_id": 201,
        "finger_slot": 1,
    },
    "admin.delete": {
        "session_token": token,
        "user_id": 201,
        "finger_slot": 1,
    },
    "admin.reregister": {
        "session_token": token,
        "user_id": 201,
        "finger_slot": 2,
    },
}

for action, payload in payloads.items():

    canonical = module.canonical_bytes(
        action,
        payload,
    )

    check(
        module.decode_signed(action, canonical)
        == payload,
        "Native canonical payload: " + action,
    )

    for other in payloads:

        if other == action:
            continue

        try:

            module.decode_signed(other, canonical)

        except module.crypto.SessionRejected:

            print(
                "PASS: Cross-action rejection:",
                action,
                "->",
                other,
            )

        else:

            raise AssertionError(
                "Cross-action payload accepted"
            )

print("=" * 76)
print("CORE 3: PRODUCTION INTEGRITY")
print("=" * 76)

for path, expected in protected.items():

    check(
        sha(path) == expected,
        "Production unchanged: " + path.name,
    )

check(
    sha(candidate)
    == "5C7896E7EBD7C91FF82A4C6756E6E43AB5426399256133058C99604EEFE91695",
    "Staged candidate unchanged",
)

print("=" * 76)
print("LEGACY REAL ECDSA REGRESSION: PASS")
print("NATIVE CANONICAL PROTOCOL: PASS")
print("PRODUCTION INTEGRITY: PASS")
print("NATIVE REAL ECDSA ACTIONS: PENDING")
print("SESSION TRANSACTION SAFETY: PENDING")
print("RESULT: STEP 24.7B PASS")
print("=" * 76)