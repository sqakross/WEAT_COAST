import ast
import sys
import sqlite3
import inspect
import importlib.util

from pathlib import Path
from unittest.mock import patch


root = Path(sys.argv[1])
candidate = Path(sys.argv[2])

sys.path.insert(0, str(root))

ast.parse(
    candidate.read_text(
        encoding="utf-8-sig"
    )
)

print("PASS: Candidate Python syntax")

spec = importlib.util.spec_from_file_location(
    "wccr_admin_http_candidate",
    candidate,
)

module = importlib.util.module_from_spec(spec)

spec.loader.exec_module(module)

assert len(module.ACTIONS) == 3
assert len(set(module.ACTIONS.values())) == 3

print("PASS: Dedicated signed action identifiers")

assert set(module.PATHS) == set(module.ACTIONS)

print("PASS: Dedicated administration paths")

guard_signature = inspect.signature(
    module.GuardedTerminalSessionAuthorization.execute
)

assert "expected_action" in guard_signature.parameters
assert "operation" in guard_signature.parameters

print("PASS: Existing signed guard interface")

challenge = "a" * 64
token = "b" * 64

begin = module.canonical_bytes(
    "admin.begin",
    {},
)

assert module.decode_signed(
    "admin.begin",
    begin,
) == {}

print("PASS: Begin canonical payload")

complete = module.canonical_bytes(
    "admin.complete",
    {
        "challenge": challenge,
        "fingerprint_id": 10,
    },
)

assert module.decode_signed(
    "admin.complete",
    complete,
)["fingerprint_id"] == 10

print("PASS: Complete canonical payload")

close = module.canonical_bytes(
    "admin.close",
    {
        "session_token": token,
    },
)

assert module.decode_signed(
    "admin.close",
    close,
)["session_token"] == token

print("PASS: Close canonical payload")


def denied(callback, label):

    try:

        callback()

    except module.crypto.SessionRejected:

        print("PASS:", label)
        return

    raise AssertionError(label)


denied(
    lambda: module.canonical_bytes(
        "admin.begin",
        {"user_id": 1},
    ),
    "Client-supplied actor rejected",
)

denied(
    lambda: module.canonical_bytes(
        "admin.complete",
        {
            "challenge": challenge,
            "fingerprint_id": 10,
            "user_id": 1,
        },
    ),
    "Client-supplied administrator identity rejected",
)

denied(
    lambda: module.canonical_bytes(
        "admin.complete",
        {
            "challenge": challenge,
            "fingerprint_id": True,
        },
    ),
    "Boolean fingerprint rejected",
)

denied(
    lambda: module.canonical_bytes(
        "admin.complete",
        {
            "challenge": challenge,
            "fingerprint_id": 65535,
        },
    ),
    "Out-of-range fingerprint rejected",
)

denied(
    lambda: module.canonical_bytes(
        "admin.complete",
        {
            "challenge": "invalid",
            "fingerprint_id": 10,
        },
    ),
    "Malformed challenge rejected",
)

denied(
    lambda: module.canonical_bytes(
        "admin.close",
        {
            "session_token": "invalid",
        },
    ),
    "Malformed session token rejected",
)

denied(
    lambda: module.decode_signed(
        "admin.begin",
        complete,
    ),
    "Cross-action payload rejected",
)

denied(
    lambda: module.decode_signed(
        "admin.begin",
        begin + b" ",
    ),
    "Noncanonical signed payload rejected",
)

db = sqlite3.connect(":memory:")
db.execute("BEGIN")

calls = []


class FakeSessions:

    def begin(self, *, terminal_uid):

        calls.append(("begin", terminal_uid))

        return {
            "challenge": challenge,
            "expires_in": 30,
        }

    def complete(
        self,
        connection,
        *,
        terminal_uid,
        challenge,
        fingerprint_id,
        account_active,
    ):

        assert connection is db
        assert connection.in_transaction
        assert account_active(101) is True

        calls.append(
            ("complete", terminal_uid, fingerprint_id)
        )

        return {
            "session_token": token,
            "user_id": 101,
            "idle_timeout": 30,
        }

    def close(
        self,
        *,
        terminal_uid,
        session_token,
    ):

        calls.append(("close", terminal_uid))

        return True


class FakeGuard:

    def __init__(self, connection):

        assert connection is db

    def execute(
        self,
        *,
        expected_action,
        operation,
        **request,
    ):

        assert request["action"] == expected_action

        return operation(
            db,
            {},
            request["payload"],
        )


service = module.AdminHttpService(
    account_active=lambda connection, uid: (
        connection is db and uid == 101
    ),
    sessions=FakeSessions(),
)


def request(action, payload):

    return {
        "terminal_uid": "TEST-TERMINAL",
        "action": module.ACTIONS[action],
        "payload": module.canonical_bytes(
            action,
            payload,
        ),
    }


with patch.object(
    module,
    "GuardedTerminalSessionAuthorization",
    FakeGuard,
):

    result = service.execute(
        db,
        request("admin.begin", {}),
        "admin.begin",
    )

    assert result["challenge"] == challenge

    print("PASS: Begin operation dispatch")

    result = service.execute(
        db,
        request(
            "admin.complete",
            {
                "challenge": challenge,
                "fingerprint_id": 10,
            },
        ),
        "admin.complete",
    )

    assert result["user_id"] == 101
    assert result["idle_timeout"] == 30

    print("PASS: Complete operation dispatch")

    result = service.execute(
        db,
        request(
            "admin.close",
            {"session_token": token},
        ),
        "admin.close",
    )

    assert result["closed"] is True

    print("PASS: Close operation dispatch")

    denied(
        lambda: service.execute(
            db,
            request("admin.begin", {}),
            "admin.close",
        ),
        "Wrong signed action rejected",
    )

assert calls == [
    ("begin", "TEST-TERMINAL"),
    ("complete", "TEST-TERMINAL", 10),
    ("close", "TEST-TERMINAL"),
]

print("PASS: Exact administrative dispatch sequence")


class RejectingGuard:

    def __init__(self, connection):
        pass

    def execute(self, **kwargs):

        raise module.crypto.SessionRejected(
            "Rejected terminal signature"
        )


with patch.object(
    module,
    "GuardedTerminalSessionAuthorization",
    RejectingGuard,
):

    denied(
        lambda: service.execute(
            db,
            request("admin.begin", {}),
            "admin.begin",
        ),
        "Rejected guard prevents admin operation",
    )

assert len(calls) == 3

print("PASS: No operation after guard rejection")

db.rollback()
db.close()

print("DATABASE: ISOLATED MEMORY ONLY")
print("SIGNED GUARD: MOCKED IN DISPATCH TEST")
print("SESSION SERVICE: MOCKED IN DISPATCH TEST")
print("CORE ADMIN HTTP TESTS: PASS")