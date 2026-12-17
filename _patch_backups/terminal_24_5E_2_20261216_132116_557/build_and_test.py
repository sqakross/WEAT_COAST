import ast
import sys
import uuid
import sqlite3
import importlib.util
from pathlib import Path
from unittest.mock import patch

root = Path(sys.argv[1])
backup = Path(sys.argv[2])
candidate = Path(sys.argv[3])
previous_test = Path(sys.argv[4])

sys.path.insert(0, str(root))

from services import terminal_session_crypto_v1 as crypto
from services import terminal_admin_session_binding_v1 as binding
from services import terminal_admin_http_v1 as original
from services import terminal_session_authorization_v1 as auth


def check(condition, label):

    if not condition:
        raise AssertionError(label)

    print("PASS:", label, flush=True)


def replace_once(source, old, new, label):

    check(
        source.count(old) == 1,
        "Unique source anchor: " + label,
    )

    return source.replace(old, new, 1)


source = backup.read_text(encoding="utf-8-sig")

check(
    "WCCR_ADMIN_HTTP_BOUND_SESSION_V1" not in source,
    "Patch not previously installed",
)

source = replace_once(
    source,
    "class AdminHttpService:",
    (
        "from services.terminal_admin_session_binding_v1 "
        "import bound_admin_sessions\n\n"
        "# WCCR_ADMIN_HTTP_BOUND_SESSION_V1\n\n"
        "class AdminHttpService:"
    ),
    "Binding service import",
)

source = replace_once(
    source,
    "sessions=admin_sessions,",
    "sessions=bound_admin_sessions,",
    "Default bound session service",
)

source = replace_once(
    source,
    'terminal_uid = request["terminal_uid"]',
    (
        "crypto.require(type(context) is dict)\n\n"
        "            for field in (\n"
        '                "terminal_uid",\n'
        '                "scanner_uid",\n'
        '                "key_id",\n'
        '                "session_id",\n'
        "            ):\n"
        "                crypto.require(\n"
        "                    context.get(field) == request.get(field)\n"
        "                )"
    ),
    "Verified authorization context",
)

old = "terminal_uid=terminal_uid,"

check(
    source.count(old) == 3,
    "Exactly three administration session calls",
)

source = source.replace(
    old,
    "context=context,",
)

ast.parse(source)

candidate.write_text(
    source,
    encoding="utf-8",
)

print("PASS: Candidate Python syntax")

spec = importlib.util.spec_from_file_location(
    "wccr_admin_http_bound_candidate",
    candidate,
)

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

check(
    module.AdminHttpService(
        account_active=lambda conn, uid: True
    ).sessions is binding.bound_admin_sessions,
    "Default service uses secure session binding",
)

check(
    module.ACTIONS == original.ACTIONS,
    "Existing action identifiers preserved",
)

check(
    module.PATHS == original.PATHS,
    "Existing API paths preserved",
)

for action in module.ACTIONS:

    check(
        callable(
            getattr(module.AdminHttpService, {
                "admin.begin": "begin_http",
                "admin.complete": "complete_http",
                "admin.close": "close_http",
            }[action])
        ),
        "Existing HTTP handler: " + action,
    )


# Reuse the previously successful real ECDSA test.
# Only adapt the test to the new bound session service.

test_source = previous_test.read_text(
    encoding="utf-8-sig"
)

test_source = replace_once(
    test_source,
    "from services import terminal_admin_http_v1 as admin",
    "admin = WCCR_CANDIDATE",
    "ECDSA candidate injection",
)

test_source = replace_once(
    test_source,
    (
        "from services.terminal_admin_session_v1 import (\n"
        "    TerminalAdminSessions,\n"
        ")"
    ),
    (
        "from services.terminal_admin_session_binding_v1 import (\n"
        "    BoundAdminSessions as TerminalAdminSessions,\n"
        ")"
    ),
    "ECDSA bound session implementation",
)

test_source = replace_once(
    test_source,
    (
        "from services import "
        "terminal_admin_session_v1 as sessions_module"
    ),
    (
        "from services import "
        "terminal_admin_session_binding_v1 as sessions_module"
    ),
    "ECDSA identity fixture target",
)

ast.parse(test_source)

test_path = candidate.parent / "test_bound_real_ecdsa.py"

test_path.write_text(
    test_source,
    encoding="utf-8",
)

print("=" * 76)
print("REAL ECDSA REGRESSION")
print("=" * 76)

saved_argv = sys.argv[:]

try:

    sys.argv = [
        str(test_path),
        str(root),
    ]

    exec(
        compile(
            test_source,
            str(test_path),
            "exec",
        ),
        {
            "__name__": "__main__",
            "__file__": str(test_path),
            "WCCR_CANDIDATE": module,
        },
    )

finally:

    sys.argv = saved_argv


# Targeted HTTP context integration tests.
# The real cryptographic regression above is separate
# from this controlled guard fixture.

print("=" * 76)
print("HTTP CONTEXT BINDING CORE TESTS")
print("=" * 76)

db = sqlite3.connect(":memory:")

db.execute("PRAGMA foreign_keys=ON")
db.execute("BEGIN")

clock = [1000.0]

sessions = binding.BoundAdminSessions(
    clock=lambda: clock[0]
)

allowed = {101, 102}

context = {
    "terminal_id": 1,
    "terminal_uid": "TEST-TERMINAL",
    "scanner_uid": "02:00:00:00:00:01",
    "key_id": str(uuid.uuid4()),
    "session_id": str(uuid.uuid4()),
}

verified_context = dict(context)


class ControlledGuard:

    def __init__(self, connection):

        self.connection = connection

    def execute(
        self,
        *,
        expected_action,
        operation,
        **request,
    ):

        check(
            request["action"] == expected_action,
            "Expected action enforced",
        )

        return operation(
            self.connection,
            dict(verified_context),
            request["payload"],
        )


def identity(
    connection,
    *,
    terminal_uid,
    fingerprint_id,
    account_active,
):

    check(
        connection is db
        and connection.in_transaction,
        "Identity uses guarded transaction",
    )

    uid = {
        10: 101,
        11: 101,
        20: 102,
    }.get(fingerprint_id)

    if uid is None or not account_active(uid):

        raise binding.AdminIdentityRejected(
            "Access denied"
        )

    return {
        "user_id": uid,
        "terminal_uid": terminal_uid,
        "fingerprint_id": fingerprint_id,
    }


service = module.AdminHttpService(
    account_active=lambda conn, uid: (
        conn is db and uid in allowed
    ),
    sessions=sessions,
)


def send(action, payload, ctx=None):

    selected = context if ctx is None else ctx

    data = {
        "terminal_uid": selected["terminal_uid"],
        "scanner_uid": selected["scanner_uid"],
        "key_id": selected["key_id"],
        "session_id": selected["session_id"],
        "action": module.ACTIONS[action],
        "payload": module.canonical_bytes(
            action,
            payload,
        ),
    }

    return service.execute(
        db,
        data,
        action,
    )


def denied(callback, label):

    try:
        callback()

    except crypto.SessionRejected:
        print("PASS:", label)
        return

    raise AssertionError(label)


with patch.object(
    module,
    "GuardedTerminalSessionAuthorization",
    ControlledGuard,
), patch.object(
    binding,
    "resolve_admin_identity",
    side_effect=identity,
):

    challenge = send(
        "admin.begin",
        {},
    )["challenge"]

    rotated = {
        **context,
        "session_id": str(uuid.uuid4()),
    }

    verified_context.update(rotated)

    denied(
        lambda: send(
            "admin.complete",
            {
                "challenge": challenge,
                "fingerprint_id": 10,
            },
            rotated,
        ),
        "Challenge cannot cross signed sessions",
    )

    verified_context.update(context)

    result = send(
        "admin.complete",
        {
            "challenge": challenge,
            "fingerprint_id": 10,
        },
    )

    token = result["session_token"]

    check(
        result["user_id"] == 101,
        "HTTP authentication returns resolved employee",
    )

    check(
        result["idle_timeout"] == 30,
        "HTTP preserves 30 second inactivity",
    )

    for field, value in (
        ("terminal_uid", "OTHER-TERMINAL"),
        ("scanner_uid", "02:00:00:00:00:02"),
        ("key_id", str(uuid.uuid4())),
        ("session_id", str(uuid.uuid4())),
    ):

        verified_context.update(context)
        verified_context[field] = value

        denied(
            lambda: send(
                "admin.close",
                {"session_token": token},
            ),
            "Envelope/context mismatch rejected: " + field,
        )

    verified_context.update(rotated)

    denied(
        lambda: send(
            "admin.close",
            {"session_token": token},
            rotated,
        ),
        "Old admin token cannot cross signed sessions",
    )

    verified_context.update(context)

    check(
        send(
            "admin.close",
            {"session_token": token},
        )["closed"] is True,
        "Original bound HTTP session closes correctly",
    )

    challenge = send(
        "admin.begin",
        {},
    )["challenge"]

    result = send(
        "admin.complete",
        {
            "challenge": challenge,
            "fingerprint_id": 20,
        },
    )

    check(
        result["user_id"] == 102,
        "Delegated employee HTTP authorization",
    )

    clock[0] += 30

    check(
        send(
            "admin.close",
            {
                "session_token": result["session_token"],
            },
        )["closed"] is False,
        "Expired HTTP admin session cannot remain active",
    )

    challenge = send(
        "admin.begin",
        {},
    )["challenge"]

    allowed.remove(101)

    denied(
        lambda: send(
            "admin.complete",
            {
                "challenge": challenge,
                "fingerprint_id": 10,
            },
        ),
        "Employee without current permission rejected",
    )

    verified_context.clear()

    denied(
        lambda: send("admin.begin", {}),
        "Missing verified context rejected",
    )

db.rollback()
db.close()

print("=" * 76)
print("HTTP SESSION BINDING: ACTUAL")
print("ECDSA VERIFICATION: ACTUAL")
print("BIOMETRIC RESOLVER: MOCKED")
print("DATABASE: ISOLATED MEMORY ONLY")
print("CORE HTTP BINDING INTEGRATION: PASS")
print("=" * 76)