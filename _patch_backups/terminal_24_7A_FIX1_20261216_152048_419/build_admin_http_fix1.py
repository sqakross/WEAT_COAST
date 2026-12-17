import ast
import hashlib
import importlib.util
import shutil
import sqlite3
import sys
from pathlib import Path
from unittest.mock import patch

root = Path(sys.argv[1])
stage = Path(sys.argv[2])

sys.path.insert(0, str(root))

services = root / "services"

def check(condition, label):
    if not condition:
        raise AssertionError(label)
    print("PASS:", label, flush=True)

def digest(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()

http_name = "terminal_admin_http_v1.py"

protected = {
    http_name:
        "EE2D3D1120CADA2D84DA12C826FA754F245F42E59D11D36ACC9930E7C3F7158E",
    "terminal_admin_scanner_safety_v1.py":
        "67120096AFEFA5647E51B993D7C1F89418F1D6AC14EAA1C23BCD5A5834885F70",
    "terminal_admin_employee_operations_v1.py":
        "76CE7689BB67B756B0E85473F8BC5C08212554D8D69A92BF34FDC47F07C52C1A",
    "terminal_admin_employee_catalog_v1.py":
        "542B2CDC1A7883CB772A7582AD687601E390B82F769446FE8E177D31734ACDA6",
    "terminal_admin_session_binding_v1.py":
        "70D5BE6B958DD9D3053EBEA724E4DD28F2D57D6A67D7132AE8CFEB7787E8BC0D",
    "terminal_employee_delete_intent_v1.py":
        "A187563895EB0859AD16315F38B062D485136C0D0F5173B6C0CAA2BCD4420887",
    "terminal_employee_delete_router_v1.py":
        "C8C2E548185D9D1FD82A590543DCACB36E8486EE6A3A26EFCCA2C170E315BEB8",
    "terminal_admin_replacement_continuation_v1.py":
        "F2594B48DF69BD88CCF4F64048E0EF776285DD07391EF1FBEBB1D0D4CEB465F7",
}

for name, expected in protected.items():
    check(
        digest(services / name) == expected,
        "Production checkpoint: " + name,
    )

original_dir = stage / "original"
candidate_dir = stage / "candidate"

original_dir.mkdir()
candidate_dir.mkdir()

shutil.copy2(
    services / http_name,
    original_dir / http_name,
)

check(
    digest(original_dir / http_name)
    == protected[http_name],
    "Original HTTP backup verified",
)

from services import terminal_admin_http_v1 as original
from services import terminal_admin_employee_catalog_v1
from services import terminal_admin_employee_operations_v1

source = (
    original_dir / http_name
).read_text(encoding="utf-8-sig")

tree = ast.parse(source)

# ============================================================
# LOCATE THE EXISTING SIGNED HTTP CONTRACT
# ============================================================

functions = {
    node.name: node
    for node in tree.body
    if isinstance(node, ast.FunctionDef)
}

classes = {
    node.name: node
    for node in tree.body
    if isinstance(node, ast.ClassDef)
}

check(
    "normalize" in functions
    and "canonical_bytes" in functions
    and "decode_signed" in functions
    and "parse_request" in functions,
    "Existing signed payload contract located",
)

check(
    "AdminHttpService" in classes,
    "Existing HTTP service located",
)

methods = {
    node.name: node
    for node in classes["AdminHttpService"].body
    if isinstance(node, ast.FunctionDef)
}

check(
    {"execute", "dispatch", "begin_http",
     "complete_http", "close_http"} <= set(methods),
    "Existing HTTP methods located",
)

check(
    original.ACTIONS == {
        "admin.begin": "ADMIN_BEGIN",
        "admin.complete": "ADMIN_COMPLETE",
        "admin.close": "ADMIN_CLOSE",
    },
    "Exact original action registry",
)

# ============================================================
# EXTEND EXISTING SERVICE WITHOUT REPLACING CRYPTO
# ============================================================

extension = '''

# WCCR_SIGNED_NATIVE_ADMIN_HTTP_V1

from services.terminal_admin_employee_catalog_v1 import (
    employee_catalog,
)

from services.terminal_admin_employee_operations_v1 import (
    register_fingerprint,
    delete_fingerprint,
    reregister_fingerprint,
)

NATIVE_ACTIONS = {
    "admin.catalog": "ADMIN_CATALOG",
    "admin.register": "ADMIN_REGISTER",
    "admin.delete": "ADMIN_DELETE",
    "admin.reregister": "ADMIN_REREGISTER",
}

NATIVE_OPERATIONS = frozenset((
    "admin.register",
    "admin.delete",
    "admin.reregister",
))

ACTIONS.update(NATIVE_ACTIONS)

PATHS.update({
    action: "/api/mobile/v2/terminal/admin/"
        + action.split(".", 1)[1]
    for action in NATIVE_ACTIONS
})

_original_normalize = normalize


def normalize(action, payload):

    if action not in NATIVE_ACTIONS:
        return _original_normalize(action, payload)

    crypto.require(type(payload) is dict)

    fields = {"session_token"}

    if action in NATIVE_OPERATIONS:
        fields.update(("user_id", "finger_slot"))

    crypto.require(set(payload) == fields)

    token = payload["session_token"]

    crypto.require(
        type(token) is str
        and len(token) == 64
        and all(c in "0123456789abcdef" for c in token)
    )

    result = {"session_token": token}

    if action in NATIVE_OPERATIONS:

        user_id = payload["user_id"]
        finger_slot = payload["finger_slot"]

        crypto.require(
            type(user_id) is int
            and 0 < user_id <= 9223372036854775807
        )

        crypto.require(
            type(finger_slot) is int
            and finger_slot in (1, 2)
        )

        result.update({
            "user_id": user_id,
            "finger_slot": finger_slot,
        })

    return result


def execute_native_operation(
    service,
    connection,
    *,
    context,
    action,
    payload,
):

    crypto.require(action in NATIVE_ACTIONS)

    crypto.require(
        isinstance(context, dict)
        and context.get("action") == ACTIONS[action]
        and connection.in_transaction
    )

    payload = normalize(action, payload)

    common = {
        "context": context,
        "session_token": payload["session_token"],
        "account_active": lambda uid:
            service.account_active(connection, uid),
        "sessions": service.sessions,
    }

    if action == "admin.catalog":

        return employee_catalog(
            connection,
            **common,
        )

    handlers = {
        "admin.register": register_fingerprint,
        "admin.delete": delete_fingerprint,
        "admin.reregister": reregister_fingerprint,
    }

    return handlers[action](
        connection,
        user_id=payload["user_id"],
        finger_slot=payload["finger_slot"],
        **common,
    )


class NativeAdminHttpService(AdminHttpService):

    def execute(self, conn, data, action):

        if action not in NATIVE_ACTIONS:
            return super().execute(conn, data, action)

        crypto.require(type(data) is dict)

        request = dict(data)

        expected_action = ACTIONS[action]

        crypto.require(
            request.get("action") == expected_action
        )

        def operation(
            connection,
            context,
            signed_payload,
        ):

            crypto.require(
                connection is conn
                and connection.in_transaction
            )

            crypto.require(
                isinstance(context, dict)
            )

            for field in (
                "terminal_uid",
                "scanner_uid",
                "key_id",
                "session_id",
            ):

                crypto.require(
                    context.get(field) == request.get(field)
                )

            payload = decode_signed(
                action,
                signed_payload,
            )

            try:

                return execute_native_operation(
                    self,
                    connection,
                    context=context,
                    action=action,
                    payload=payload,
                )

            except (
                PermissionError,
                ValueError,
                TypeError,
            ) as exc:

                raise crypto.SessionRejected(
                    "Native administration rejected"
                ) from exc

        return GuardedTerminalSessionAuthorization(
            conn
        ).execute(
            **request,
            expected_action=expected_action,
            operation=operation,
        )

    def catalog_http(self, raw, conn):

        return self.dispatch(
            raw, conn, "admin.catalog"
        )

    def register_http(self, raw, conn):

        return self.dispatch(
            raw, conn, "admin.register"
        )

    def delete_http(self, raw, conn):

        return self.dispatch(
            raw, conn, "admin.delete"
        )

    def reregister_http(self, raw, conn):

        return self.dispatch(
            raw, conn, "admin.reregister"
        )
'''

# Reuse the actual argument order from existing methods.

# WCCR HTTP WRAPPER CONTRACT FIX1

close_method = methods["close_http"]

check(
    ast.dump(close_method.args)
    == ast.dump(
        ast.parse("def close_http(self): pass")
        .body[0].args
    ),
    "Exact original close_http(self) signature",
)

check(
    len(close_method.body) == 1
    and isinstance(close_method.body[0], ast.Return),
    "Original HTTP wrapper return contract",
)

close_call = close_method.body[0].value

check(
    ast.dump(close_call)
    == ast.dump(
        ast.parse(
            'self.dispatch("admin.close")',
            mode="eval",
        ).body
    ),
    "Exact original dispatch(action) contract",
)

for action in (
    "catalog",
    "register",
    "delete",
    "reregister",
):

    old = (
        f'    def {action}_http(self, raw, conn):\n\n'
        f'        return self.dispatch(\n'
        f'            raw, conn, "admin.{action}"\n'
        f'        )'
    )

    new = (
        f'    def {action}_http(self):\n\n'
        f'        return self.dispatch("admin.{action}")'
    )

    check(
        extension.count(old) == 1,
        "Unique wrapper anchor: " + action,
    )

    extension = extension.replace(old, new, 1)

extension += """

PAYLOAD_FIELDS.update({
    "admin.catalog": {"session_token"},
    "admin.register": {
        "session_token", "user_id", "finger_slot"
    },
    "admin.delete": {
        "session_token", "user_id", "finger_slot"
    },
    "admin.reregister": {
        "session_token", "user_id", "finger_slot"
    },
})
"""


candidate_source = source + extension

compile(
    candidate_source,
    http_name,
    "exec",
)

candidate_path = candidate_dir / http_name

candidate_path.write_bytes(
    candidate_source.encode("utf-8")
)

candidate_tree = ast.parse(candidate_source)

for old, new in zip(
    tree.body,
    candidate_tree.body,
):

    check(
        ast.dump(old) == ast.dump(new),
        "Original HTTP AST preserved",
    )

# ============================================================
# LOAD ACTUAL CANDIDATE
# ============================================================

qualified = "services.terminal_admin_http_v1"

spec = importlib.util.spec_from_file_location(
    qualified,
    candidate_path,
)

module = importlib.util.module_from_spec(spec)

sys.modules[qualified] = module

spec.loader.exec_module(module)

check(
    Path(module.__file__).resolve()
    == candidate_path.resolve(),
    "Actual HTTP candidate loaded",
)

for action, signed_action in original.ACTIONS.items():

    check(
        module.ACTIONS[action] == signed_action,
        "Original action preserved: " + action,
    )

    check(
        module.PATHS[action] == original.PATHS[action],
        "Original path preserved: " + action,
    )

check(
    len(module.ACTIONS) == 7,
    "Seven signed administrative actions",
)

# ============================================================
# ============================================================
# CORE 0: ACTUAL HTTP WRAPPER CONTRACT
# ============================================================

import inspect

check(
    set(module.ACTIONS)
    == set(module.PATHS)
    == set(module.PAYLOAD_FIELDS),
    "Complete signed action registry",
)

wrapper_service = module.NativeAdminHttpService(
    account_active=lambda connection, uid: False,
)

for action in module.ACTIONS:

    method_name = (
        action.split(".", 1)[1] + "_http"
    )

    method = getattr(
        wrapper_service,
        method_name,
    )

    check(
        len(inspect.signature(method).parameters) == 0,
        "Flask-compatible wrapper: " + method_name,
    )

    with patch.object(
        wrapper_service,
        "dispatch",
        return_value={"action": action},
    ) as dispatch_mock:

        result = method()

        check(
            result == {"action": action},
            "Wrapper returns dispatch result: " + action,
        )

        dispatch_mock.assert_called_once_with(action)

        print(
            "PASS: Exact dispatch action:",
            action,
        )

# ============================================================
# CORE 1: CANONICAL PAYLOADS
# ============================================================

token = "a" * 64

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
        "finger_slot": 2,
    },
    "admin.reregister": {
        "session_token": token,
        "user_id": 201,
        "finger_slot": 1,
    },
}

for action, payload in payloads.items():

    normalized = module.normalize(
        action, payload
    )

    check(
        normalized == payload,
        "Normalized payload: " + action,
    )

    canonical = module.canonical_bytes(
        action, payload
    )

    check(
        isinstance(canonical, bytes),
        "Canonical bytes: " + action,
    )

    check(
        module.decode_signed(
            action, canonical
        ) == payload,
        "Signed payload round trip: " + action,
    )

    reversed_payload = dict(
        reversed(list(payload.items()))
    )

    check(
        module.canonical_bytes(
            action, reversed_payload
        ) == canonical,
        "Canonical ordering: " + action,
    )

# ============================================================
# CORE 2: INVALID PAYLOADS
# ============================================================

def rejected(callback, label):

    try:
        callback()

    except module.crypto.SessionRejected:
        check(True, label)

    else:
        raise AssertionError(label)

valid = payloads["admin.register"]

invalid_payloads = [
    {},
    None,
    [],
    dict(valid, user_id=0),
    dict(valid, user_id=-1),
    dict(valid, user_id=True),
    dict(valid, user_id="201"),
    dict(valid, user_id=9223372036854775808),
    dict(valid, finger_slot=0),
    dict(valid, finger_slot=3),
    dict(valid, finger_slot=True),
    dict(valid, finger_slot="1"),
    dict(valid, session_token="invalid"),
    dict(valid, session_token="A" * 64),
    dict(valid, actor_id=101),
    dict(valid, terminal_id=2),
    dict(valid, fingerprint_id=10),
    dict(valid, operation="clear_all"),
]

for index, payload in enumerate(invalid_payloads):

    rejected(
        lambda: module.normalize(
            "admin.register", payload
        ),
        "Invalid payload rejected: " + str(index),
    )

rejected(
    lambda: module.normalize(
        "admin.catalog",
        dict(
            payloads["admin.catalog"],
            user_id=201,
        ),
    ),
    "Catalog rejects target substitution",
)

for action, payload in payloads.items():

    signed = module.canonical_bytes(
        action, payload
    )

    rejected(
        lambda: module.decode_signed(
            action, signed + b" "
        ),
        "Noncanonical payload rejected: " + action,
    )

    for other in payloads:

        if other != action:

            rejected(
                lambda: module.decode_signed(
                    other, signed
                ),
                "Cross-action payload rejected: "
                + action + " -> " + other,
            )

# ============================================================
# CORE 3: LEGACY CONTRACT
# ============================================================

legacy = {
    "admin.begin": {},
    "admin.complete": {
        "challenge": "b" * 64,
        "fingerprint_id": 10,
    },
    "admin.close": {
        "session_token": token,
    },
}

for action, payload in legacy.items():

    check(
        module.normalize(action, payload)
        == original.normalize(action, payload),
        "Legacy normalization unchanged: " + action,
    )

    check(
        module.canonical_bytes(action, payload)
        == original.canonical_bytes(action, payload),
        "Legacy canonical bytes unchanged: " + action,
    )

# ============================================================
# CORE 4: NATIVE OPERATION ROUTING
# ============================================================

db = sqlite3.connect(":memory:")

db.execute("PRAGMA foreign_keys=ON")
db.execute("BEGIN")

check(
    db.execute(
        "PRAGMA database_list"
    ).fetchone()[2] == "",
    "Isolated SQLite memory only",
)

class SessionFixture:
    pass

sessions = SessionFixture()

service = module.NativeAdminHttpService(
    account_active=lambda connection, uid:
        connection is db and uid in (101, 201),
    sessions=sessions,
)

calls = []

def handler(name):

    def invoke(connection, **kwargs):

        check(
            connection is db,
            "Correct operation connection",
        )

        check(
            kwargs["sessions"] is sessions,
            "Original bound session provider passed",
        )

        check(
            kwargs["session_token"] == token,
            "Exact session token passed",
        )

        check(
            kwargs["account_active"](201) is True,
            "Account activity callback preserved",
        )

        check(
            kwargs["account_active"](999) is False,
            "Unknown account rejected by callback",
        )

        calls.append((name, kwargs))

        return {"test_operation": name}

    return invoke

with (
    patch.object(
        module,
        "employee_catalog",
        handler("catalog"),
    ),
    patch.object(
        module,
        "register_fingerprint",
        handler("register"),
    ),
    patch.object(
        module,
        "delete_fingerprint",
        handler("delete"),
    ),
    patch.object(
        module,
        "reregister_fingerprint",
        handler("reregister"),
    ),
):

    for action, payload in payloads.items():

        name = action.split(".", 1)[1]

        context = {
            "terminal_id": 1,
            "action": module.ACTIONS[action],
        }

        result = module.execute_native_operation(
            service,
            db,
            context=context,
            action=action,
            payload=payload,
        )

        check(
            result == {"test_operation": name},
            "Correct native handler: " + name,
        )

        check(
            calls[-1][1]["context"] is context,
            "Exact signed context forwarded",
        )

        if action in module.NATIVE_OPERATIONS:

            check(
                calls[-1][1]["user_id"]
                == payload["user_id"]
                and calls[-1][1]["finger_slot"]
                == payload["finger_slot"],
                "Exact target and slot forwarded",
            )

        else:

            check(
                "user_id" not in calls[-1][1]
                and "finger_slot" not in calls[-1][1],
                "Catalog has no mutation target",
            )

        before = len(calls)

        rejected(
            lambda: module.execute_native_operation(
                service,
                db,
                context={
                    "terminal_id": 1,
                    "action": "ADMIN_CLOSE",
                },
                action=action,
                payload=payload,
            ),
            "Wrong signed context rejected",
        )

        check(
            len(calls) == before,
            "Rejected context cannot reach handler",
        )

check(
    len(calls) == 4,
    "Exactly four native handlers reached",
)

db.rollback()

rejected(
    lambda: module.execute_native_operation(
        service,
        db,
        context={
            "terminal_id": 1,
            "action": "ADMIN_CATALOG",
        },
        action="admin.catalog",
        payload=payloads["admin.catalog"],
    ),
    "Missing transaction rejected",
)

db.close()

# ============================================================
# FINAL STAGING VERIFICATION
# ============================================================

for name, expected in protected.items():

    check(
        digest(services / name) == expected,
        "Production unchanged: " + name,
    )

print("=" * 76)
print("CANDIDATE:", candidate_path)
print("SHA256:", digest(candidate_path))

for index, line in enumerate(
    candidate_source.splitlines(), 1
):

    print(f"{index:06d}: {line}")

print("=" * 76)
print("CANONICAL PAYLOAD CORE: PASS")
print("INVALID PAYLOAD CORE: PASS")
print("LEGACY CONTRACT CORE: PASS")
print("NATIVE ROUTING CORE: PASS")
print("REAL ECDSA REGRESSION: PENDING")
print("SESSION TRANSACTION SAFETY: PENDING")
print("HTTP ROUTE ACTIVATION: PENDING")
print("PRODUCTION INSTALLATION: PENDING")
print("RESULT: STEP 24.7A HTTP STAGING PASS")