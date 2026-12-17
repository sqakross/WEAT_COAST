import ast
import hashlib
import importlib.util
import sqlite3
import sys

from pathlib import Path
from unittest.mock import patch

root = Path(sys.argv[1])
previous = Path(sys.argv[2])
stage = Path(sys.argv[3])

sys.path.insert(0, str(root))

def check(condition, label):

    if not condition:
        raise AssertionError(label)

    print("PASS:", label, flush=True)

def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()

check(
    sha(previous)
    == "5C7896E7EBD7C91FF82A4C6756E6E43AB5426399256133058C99604EEFE91695",
    "Verified signed HTTP candidate",
)

services = root / "services"

protected = {
    path: sha(path)
    for path in services.glob("terminal_*.py")
}

binding_path = (
    services / "terminal_admin_session_binding_v1.py"
)

check(
    sha(binding_path)
    == "70D5BE6B958DD9D3053EBEA724E4DD28F2D57D6A67D7132AE8CFEB7787E8BC0D",
    "Exact bound session checkpoint",
)

from services import terminal_admin_session_binding_v1 as binding

source = previous.read_text(
    encoding="utf-8-sig"
)

tree = ast.parse(source)

extension = '''

# WCCR_ADMIN_TRANSACTION_SAFETY_V1

class TransactionSafeAdminHttpService(
    NativeAdminHttpService
):

    def execute(self, conn, data, action):

        sessions = self.sessions

        # The session lock serializes administrative
        # state changes through the signed transaction.

        with sessions._lock:

            entered = False
            verified_uid = None
            activity_completed = False

            original_guard = (
                GuardedTerminalSessionAuthorization
            )

            # No global monkey patch is used.
            # Both legacy and native actions use the
            # same transaction boundary.

            crypto.require(action in ACTIONS)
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

                nonlocal entered
                nonlocal verified_uid
                nonlocal activity_completed

                crypto.require(
                    connection is conn
                    and connection.in_transaction
                    and isinstance(context, dict)
                )

                for field in (
                    "terminal_uid",
                    "scanner_uid",
                    "key_id",
                    "session_id",
                ):

                    crypto.require(
                        context.get(field)
                        == request.get(field)
                    )

                crypto.require(
                    context.get("action")
                    == expected_action
                )

                payload = decode_signed(
                    action,
                    signed_payload,
                )

                active = lambda uid: (
                    self.account_active(connection, uid)
                )

                try:

                    if action == "admin.begin":

                        verified_uid = context[
                            "terminal_uid"
                        ]

                        entered = True

                        return sessions.begin(
                            context=context,
                        )

                    if action == "admin.complete":

                        # A rejected or consumed challenge
                        # must not invalidate an existing
                        # successfully authenticated session.

                        result = sessions.complete(
                            connection,
                            context=context,
                            challenge=payload["challenge"],
                            fingerprint_id=payload[
                                "fingerprint_id"
                            ],
                            account_active=active,
                        )

                        # Only successful creation of a new
                        # session permits rollback invalidation.

                        verified_uid = context[
                            "terminal_uid"
                        ]

                        entered = True

                        return result

                    # Authenticate the exact bound admin
                    # token before any mutation or
                    # rollback invalidation is permitted.

                    sessions.authorize(
                        connection,
                        context=context,
                        session_token=payload[
                            "session_token"
                        ],
                        account_active=active,
                        activity=False,
                    )

                    verified_uid = context[
                        "terminal_uid"
                    ]

                    entered = True

                    if action == "admin.close":

                        return {
                            "closed": sessions.close(
                                context=context,
                                session_token=payload[
                                    "session_token"
                                ],
                            )
                        }

                    result = execute_native_operation(
                        self,
                        connection,
                        context=context,
                        action=action,
                        payload=payload,
                    )

                    if action in NATIVE_OPERATIONS:

                        sessions.authorize(
                            connection,
                            context=context,
                            session_token=payload[
                                "session_token"
                            ],
                            account_active=active,
                            activity=True,
                        )

                        activity_completed = True

                    return result

                except (
                    PermissionError,
                    ValueError,
                    TypeError,
                ) as exc:

                    raise crypto.SessionRejected(
                        "Administration rejected"
                    ) from exc

            try:

                return original_guard(conn).execute(
                    **request,
                    expected_action=expected_action,
                    operation=operation,
                )

            except BaseException:

                # Fail closed only after a verified
                # operation entered the transaction.
                # Unverified signatures and foreign
                # tokens cannot invalidate sessions.

                if entered and verified_uid is not None:

                    sessions._sessions.pop(
                        verified_uid,
                        None,
                    )

                    sessions._challenges.pop(
                        verified_uid,
                        None,
                    )

                raise
'''

candidate_source = source + extension

compile(
    candidate_source,
    str(previous),
    "exec",
)

candidate_dir = stage / "candidate"
candidate_dir.mkdir()

candidate = (
    candidate_dir / "terminal_admin_http_v1.py"
)

candidate.write_bytes(
    candidate_source.encode("utf-8")
)

candidate_tree = ast.parse(candidate_source)

check(
    all(
        ast.dump(old) == ast.dump(new)
        for old, new in zip(
            tree.body,
            candidate_tree.body,
        )
    ),
    "Previous signed HTTP implementation preserved",
)

qualified = "services.terminal_admin_http_v1"

spec = importlib.util.spec_from_file_location(
    qualified,
    candidate,
)

admin = importlib.util.module_from_spec(spec)

sys.modules[qualified] = admin

spec.loader.exec_module(admin)

check(
    Path(admin.__file__).resolve()
    == candidate.resolve(),
    "Actual transaction-safe candidate loaded",
)

# ============================================================
# ISOLATED SESSION AND TRANSACTION FIXTURE
# ============================================================

db = sqlite3.connect(":memory:")

db.execute("PRAGMA foreign_keys=ON")

db.execute(
    "CREATE TABLE mutation_test(id INTEGER PRIMARY KEY)"
)

db.commit()

clock = [1000.0]

sessions = binding.BoundAdminSessions(
    clock=lambda: clock[0],
)

context = {
    "terminal_id": 1,
    "terminal_uid": "TERMINAL-TEST-01",
    "scanner_uid": "02:00:00:00:00:01",
    "key_id": "11111111-1111-4111-8111-111111111111",
    "session_id": "22222222-2222-4222-8222-222222222222",
}

# WCCR FIX1 - ACTUAL CRYPTO IDENTITY VALIDATION

check(
    admin.crypto.terminal_identity(
        context["terminal_uid"]
    ) == context["terminal_uid"],
    "Actual terminal UID validator",
)

check(
    admin.crypto.scanner_identity(
        context["scanner_uid"]
    ) == context["scanner_uid"],
    "Actual scanner UID validator",
)

for field in ("key_id", "session_id"):

    check(
        admin.crypto.canonical_uuid(
            context[field]
        ) == context[field],
        "Actual UUID validator: " + field,
    )

check(
    binding.binding(context) == (
        context["terminal_id"],
        context["terminal_uid"],
        context["scanner_uid"],
        context["key_id"],
        context["session_id"],
    ),
    "Complete actual bound identity contract",
)

uid = context["terminal_uid"]

service = admin.TransactionSafeAdminHttpService(
    account_active=lambda connection, user_id:
        user_id == 101,
    sessions=sessions,
)

mode = {
    "reject_signature": False,
    "rollback": False,
    "handler_failure": False,
}

class GuardFixture:

    def __init__(self, connection):

        check(
            connection is db,
            "Exact isolated connection",
        )

        self.connection = connection

    def execute(
        self,
        *,
        expected_action,
        operation,
        **request,
    ):

        if mode["reject_signature"]:

            raise admin.crypto.SessionRejected(
                "Injected signature rejection"
            )

        self.connection.execute("BEGIN")

        try:

            signed_context = dict(
                context,
                action=expected_action,
            )

            result = operation(
                self.connection,
                signed_context,
                request["payload"],
            )

            if mode["rollback"]:

                raise RuntimeError(
                    "Injected transaction failure"
                )

            self.connection.commit()

            return result

        except BaseException:

            self.connection.rollback()

            raise

def invoke(action, payload):

    request = dict(context)

    request.update({
        "action": admin.ACTIONS[action],
        "payload": admin.canonical_bytes(
            action,
            payload,
        ),
    })

    return service.execute(
        db,
        request,
        action,
    )

def identity(connection, **kwargs):

    return {
        "user_id": 101,
        "terminal_uid": uid,
        "fingerprint_id": 10,
    }

def operation(connection, **kwargs):

    check(
        connection.in_transaction,
        "Native handler inside transaction",
    )

    if kwargs["context"]["action"] != "ADMIN_CATALOG":

        connection.execute(
            "INSERT INTO mutation_test DEFAULT VALUES"
        )

    if mode["handler_failure"]:

        raise PermissionError(
            "Injected native handler failure"
        )

    return {"state": "test_success"}

def rejected(callback, label):

    try:

        callback()

    except (
        admin.crypto.SessionRejected,
        RuntimeError,
        PermissionError,
    ):

        check(True, label)

    else:

        raise AssertionError(label)

def open_session():

    challenge = invoke(
        "admin.begin",
        {},
    )["challenge"]

    result = invoke(
        "admin.complete",
        {
            "challenge": challenge,
            "fingerprint_id": 10,
        },
    )

    check(
        result["idle_timeout"] == 30,
        "Exact 30-second inactivity timeout",
    )

    return result["session_token"]

def payload(token):

    return {
        "session_token": token,
        "user_id": 201,
        "finger_slot": 1,
    }

def idle():

    return sessions._sessions[uid][
        "idle_expires"
    ]

def count():

    return db.execute(
        "SELECT COUNT(*) FROM mutation_test"
    ).fetchone()[0]

from contextlib import ExitStack

with ExitStack() as stack:

    stack.enter_context(
        patch.object(
            admin,
            "GuardedTerminalSessionAuthorization",
            GuardFixture,
        )
    )

    stack.enter_context(
        patch.object(
            binding,
            "resolve_admin_identity",
            identity,
        )
    )

    for name in (
        "employee_catalog",
        "register_fingerprint",
        "delete_fingerprint",
        "reregister_fingerprint",
    ):

        stack.enter_context(
            patch.object(
                admin,
                name,
                operation,
            )
        )

    print("\nCORE 1: BACKGROUND POLLING")

    token = open_session()

    original_idle = idle()

    clock[0] += 10

    invoke(
        "admin.catalog",
        {"session_token": token},
    )

    check(
        idle() == original_idle,
        "Catalog does not refresh inactivity",
    )

    print("\nCORE 1B: STALE CHALLENGE ISOLATION")

    challenge = invoke(
        "admin.begin",
        {},
    )["challenge"]

    token = invoke(
        "admin.complete",
        {
            "challenge": challenge,
            "fingerprint_id": 10,
        },
    )["session_token"]

    original_idle = idle()

    rejected(
        lambda: invoke(
            "admin.complete",
            {
                "challenge": challenge,
                "fingerprint_id": 10,
            },
        ),
        "Consumed challenge rejected",
    )

    check(
        uid in sessions._sessions,
        "Consumed challenge preserves active session",
    )

    check(
        idle() == original_idle,
        "Rejected challenge does not extend timeout",
    )

    rejected(
        lambda: invoke(
            "admin.complete",
            {
                "challenge": "f" * 64,
                "fingerprint_id": 10,
            },
        ),
        "Unknown challenge rejected",
    )

    check(
        uid in sessions._sessions,
        "Unknown challenge preserves active session",
    )

    invoke(
        "admin.catalog",
        {"session_token": token},
    )

    check(
        idle() == original_idle,
        "Original session remains usable",
    )

    check(
        count() == 0,
        "Rejected challenges produce no database mutation",
    )

    clock[0] += 5

    print("\nCORE 2: SUCCESSFUL ACTIVITY")

    invoke(
        "admin.register",
        payload(token),
    )

    check(
        idle() == clock[0] + 30,
        "Successful operation refreshes timeout",
    )

    check(
        count() == 1,
        "Successful transaction committed",
    )

    print("\nCORE 3: INVALID SIGNATURE")

    before = idle()

    mode["reject_signature"] = True

    rejected(
        lambda: invoke(
            "admin.delete",
            payload(token),
        ),
        "Invalid signature rejected",
    )

    mode["reject_signature"] = False

    check(
        idle() == before,
        "Invalid signature cannot modify session",
    )

    check(
        count() == 1,
        "Invalid signature cannot mutate database",
    )

    print("\nCORE 4: INVALID ADMIN TOKEN")

    rejected(
        lambda: invoke(
            "admin.delete",
            payload("f" * 64),
        ),
        "Foreign admin token rejected",
    )

    check(
        idle() == before,
        "Foreign token cannot invalidate session",
    )

    print("\nCORE 5: TRANSACTION ROLLBACK")

    mode["rollback"] = True

    rejected(
        lambda: invoke(
            "admin.reregister",
            payload(token),
        ),
        "Injected transaction failure rejected",
    )

    mode["rollback"] = False

    check(
        count() == 1,
        "Native mutation rolled back",
    )

    check(
        uid not in sessions._sessions,
        "Rolled-back activity invalidates session",
    )

    rejected(
        lambda: invoke(
            "admin.catalog",
            {"session_token": token},
        ),
        "Invalidated token cannot be reused",
    )

    print("\nCORE 6: FAILED SESSION CREATION")

    challenge = invoke(
        "admin.begin",
        {},
    )["challenge"]

    mode["rollback"] = True

    rejected(
        lambda: invoke(
            "admin.complete",
            {
                "challenge": challenge,
                "fingerprint_id": 10,
            },
        ),
        "Session creation rollback rejected",
    )

    mode["rollback"] = False

    check(
        uid not in sessions._sessions,
        "Failed authentication leaves no session",
    )

    check(
        uid not in sessions._challenges,
        "Failed authentication leaves no challenge",
    )

    print("\nCORE 7: EXACT IDLE EXPIRATION")

    token = open_session()

    clock[0] += 29

    invoke(
        "admin.catalog",
        {"session_token": token},
    )

    clock[0] += 1

    rejected(
        lambda: invoke(
            "admin.catalog",
            {"session_token": token},
        ),
        "Session expires after exactly 30 seconds",
    )

    print("\nCORE 8: HANDLER FAILURE")

    token = open_session()

    mode["handler_failure"] = True

    rejected(
        lambda: invoke(
            "admin.delete",
            payload(token),
        ),
        "Native handler failure rejected",
    )

    mode["handler_failure"] = False

    check(
        count() == 1,
        "Handler failure rolls back mutation",
    )

    check(
        uid not in sessions._sessions,
        "Handler failure invalidates session",
    )

    print("\nCORE 9: ADMIN_CLOSE RESPONSE CONTRACT")

    token = open_session()

    before = idle()

    rejected(
        lambda: invoke(
            "admin.close",
            {"session_token": "f" * 64},
        ),
        "Foreign close token rejected",
    )

    check(
        uid in sessions._sessions,
        "Foreign close preserves active session",
    )

    check(
        idle() == before,
        "Foreign close does not extend session",
    )

    result = invoke(
        "admin.close",
        {"session_token": token},
    )

    check(
        type(result) is dict,
        "Close returns HTTP response object",
    )

    check(
        result == {"closed": True},
        "Exact original close response",
    )

    check(
        uid not in sessions._sessions,
        "Successful close removes session",
    )

    rejected(
        lambda: invoke(
            "admin.catalog",
            {"session_token": token},
        ),
        "Closed session token cannot be reused",
    )

    check(
        count() == 1,
        "Close does not mutate operation data",
    )

    print("\nCORE 10: ADMIN_CLOSE ROLLBACK")

    token = open_session()

    mode["rollback"] = True

    rejected(
        lambda: invoke(
            "admin.close",
            {"session_token": token},
        ),
        "Close transaction failure rejected",
    )

    mode["rollback"] = False

    check(
        uid not in sessions._sessions,
        "Failed close remains fail-closed",
    )

    rejected(
        lambda: invoke(
            "admin.catalog",
            {"session_token": token},
        ),
        "Failed close cannot resurrect token",
    )

check(
    not db.in_transaction,
    "No leaked SQLite transaction",
)

check(
    db.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0] == "ok",
    "SQLite integrity",
)

check(
    db.execute(
        "PRAGMA foreign_key_check"
    ).fetchall() == [],
    "SQLite foreign key integrity",
)

db.close()

for path, expected in protected.items():

    check(
        sha(path) == expected,
        "Production unchanged: " + path.name,
    )

print("=" * 76)
print("CANDIDATE:", candidate)
print("SHA256:", sha(candidate))

print("ACTUAL BOUND SESSION: PASS")
print("IDLE TIMEOUT CORE: PASS")
print("ROLLBACK CORE: PASS")
print("INVALID TOKEN CORE: PASS")
print("TRANSACTION GUARD: CONTROLLED FIXTURE")
print("REAL GUARD REGRESSION: PENDING")
print("PRODUCTION INSTALLATION: PENDING")
print("RESULT: STEP 24.7D STAGING PASS")
print("=" * 76)