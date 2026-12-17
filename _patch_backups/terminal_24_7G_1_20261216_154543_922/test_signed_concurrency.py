import ast
import hashlib
import importlib.util
import sqlite3
import sys
import threading

from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack

root = Path(sys.argv[1])
candidate = Path(sys.argv[2])
fixture = Path(sys.argv[3])
stage = Path(sys.argv[4])

sys.path.insert(0, str(root))


def check(condition, label):

    if not condition:
        raise AssertionError(label)

    print("PASS:", label, flush=True)


def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()


protected = {
    p: sha(p)
    for p in (root / "services").glob("terminal_*.py")
}

candidate_hash = sha(candidate)
fixture_hash = sha(fixture)

from services import terminal_session_runtime_guard_v1 as runtime
from services import terminal_session_policy_v1 as policy
from services import terminal_session_crypto_v1 as crypto
from services import terminal_admin_session_binding_v1 as binding

guard_class = runtime.GuardedTerminalSessionAuthorization
actual_transaction = guard_class._transaction

qualified = "services.terminal_admin_http_v1"

spec = importlib.util.spec_from_file_location(
    qualified,
    candidate,
)

admin = importlib.util.module_from_spec(spec)

sys.modules[qualified] = admin
spec.loader.exec_module(admin)

check(
    admin.GuardedTerminalSessionAuthorization is guard_class,
    "Exact production transaction guard",
)

source = fixture.read_text(encoding="utf-8-sig")
tree = ast.parse(source)

# Reuse only fixture initialization and signing helpers.
# Do not execute its previous transaction tests.

boundary = [
    n for n in tree.body
    if isinstance(n, ast.With)
    and any(
        "GuardedTerminalSessionAuthorization"
        in ast.unparse(item.context_expr)
        for item in n.items
    )
]

check(
    len(boundary) == 1,
    "Unique existing signed fixture boundary",
)

prefix = ast.Module(
    body=[
        n for n in tree.body
        if n.lineno < boundary[0].lineno
    ],
    type_ignores=[],
)

namespace = {
    "__name__": "__main__",
    "__file__": str(fixture),
    "WCCR_CANDIDATE": admin,
}

saved_argv = sys.argv[:]

try:

    sys.argv = [str(fixture), str(root)]

    exec(
        compile(prefix, str(fixture), "exec"),
        namespace,
    )

finally:

    sys.argv = saved_argv

original_db = namespace["db"]

check(
    isinstance(original_db, sqlite3.Connection),
    "Existing isolated session database",
)

check(
    original_db.execute(
        "PRAGMA database_list"
    ).fetchone()[2] == "",
    "Fixture database is memory only",
)

check(
    not original_db.in_transaction,
    "Fixture initialization committed",
)

db_path = stage / "signed_concurrency.sqlite3"

check(
    not db_path.exists(),
    "Fresh concurrency database",
)

main = sqlite3.connect(str(db_path), timeout=5)

original_db.backup(main)

main.execute("PRAGMA journal_mode=WAL")
main.execute("PRAGMA foreign_keys=ON")

main.execute("""
    CREATE TABLE wccr_core_probe (
        request_id TEXT PRIMARY KEY,
        operation TEXT NOT NULL
    )
""")

main.commit()

sessions = namespace["sessions"]
signed_request = namespace["signed_request"]
envelope = namespace["envelope"]

check(
    isinstance(sessions, binding.BoundAdminSessions),
    "Actual bound administrative sessions",
)

allowed = namespace["allowed"]

fingerprints = namespace["fingerprints"]


def verify_connection(conn):

    path = conn.execute(
        "PRAGMA database_list"
    ).fetchone()[2]

    check(
        Path(path).resolve() == db_path.resolve(),
        "Isolated database connection",
    )


class PolicyFixture:

    def __init__(self, conn, *, authorize):

        verify_connection(conn)

    def reconcile_disabled_trust(self):

        return None


def identity(
    connection,
    *,
    terminal_uid,
    fingerprint_id,
    account_active,
):

    verify_connection(connection)

    check(
        connection.in_transaction,
        "Identity resolved inside actual transaction",
    )

    user_id = fingerprints.get(fingerprint_id)

    if user_id not in allowed or not account_active(user_id):

        raise binding.AdminIdentityRejected(
            "Access denied"
        )

    return {
        "user_id": user_id,
        "terminal_uid": terminal_uid,
        "fingerprint_id": fingerprint_id,
    }


service = admin.TransactionSafeAdminHttpService(
    account_active=lambda conn, uid: uid in allowed,
    sessions=sessions,
)

fixture_guard = namespace["IsolatedGuard"]

# Retain only the previously verified key/time fixture.
# Inherit the actual production transaction implementation.

class ActualGuard(guard_class):

    _now = fixture_guard._now
    _advance = fixture_guard._advance
    _active_key = fixture_guard._active_key


check(
    ActualGuard._transaction is actual_transaction,
    "Production transaction implementation inherited",
)

check(
    ActualGuard.execute is guard_class.execute,
    "Production signed authorization inherited",
)


def prepare(action, payload, **kwargs):

    data = signed_request(action, payload, **kwargs)

    parsed = admin.parse_request(
        envelope(data, payload),
        action,
    )

    check(
        parsed == data,
        "Actual signed HTTP envelope parsed",
    )

    return parsed


def execute(conn, action, data):

    verify_connection(conn)

    result = service.execute(
        conn,
        data,
        action,
    )

    check(
        not conn.in_transaction,
        "Signed request transaction committed",
    )

    return result


def send(conn, action, payload):

    return execute(
        conn,
        action,
        prepare(action, payload),
    )


def rejected(callback, label):

    try:

        callback()

    except crypto.SessionRejected:

        print("PASS:", label, flush=True)

    else:

        raise AssertionError(label)


def request_count():

    return main.execute("""
        SELECT COUNT(*)
        FROM wccr_terminal_session_requests_v1
    """).fetchone()[0]


entered = threading.Event()
release = threading.Event()
second_started = threading.Event()
second_entered = threading.Event()

results = {}
errors = []
order = []

mode = {
    "block": True,
    "fail_commit": False,
}


def catalog_handler(
    connection,
    *,
    context,
    session_token,
    account_active,
    sessions,
):

    verify_connection(connection)

    check(
        connection.in_transaction,
        "Catalog handler inside actual transaction",
    )

    identity_data = sessions.authorize(
        connection,
        context=context,
        session_token=session_token,
        account_active=account_active,
        activity=False,
    )

    check(
        identity_data["user_id"] == 101,
        "Exact authenticated administrator",
    )

    return {
        "terminal_id": context["terminal_id"],
        "employees": [],
    }


def register_handler(
    connection,
    *,
    context,
    session_token,
    account_active,
    sessions,
    user_id,
    finger_slot,
):

    verify_connection(connection)

    check(
        connection.in_transaction,
        "Mutation inside actual signed transaction",
    )

    check(
        user_id == 201 and finger_slot == 2,
        "Exact signed employee and finger slot",
    )

    request_id = context["request_id"]

    connection.execute(
        "INSERT INTO wccr_core_probe VALUES (?,?)",
        (request_id, "register"),
    )

    order.append("first_operation")

    if mode["fail_commit"]:

        connection.execute(
            "INSERT INTO core_child VALUES (1,999)"
        )

    if mode["block"]:

        entered.set()

        if not release.wait(5):

            raise RuntimeError("Release timeout")

    return {
        "user_id": user_id,
        "finger_slot": finger_slot,
        "state": "queued",
    }


with ExitStack() as stack:

    stack.enter_context(patch.object(
        admin,
        "GuardedTerminalSessionAuthorization",
        ActualGuard,
    ))

    stack.enter_context(patch.object(
        policy,
        "GlobalSessionPolicyController",
        PolicyFixture,
    ))

    stack.enter_context(patch.object(
        policy,
        "require_enabled",
        return_value=1,
    ))

    stack.enter_context(patch.object(
        policy,
        "trust_enabled",
        return_value=True,
    ))

    stack.enter_context(patch.object(
        binding,
        "resolve_admin_identity",
        side_effect=identity,
    ))

    stack.enter_context(patch.object(
        admin,
        "employee_catalog",
        catalog_handler,
    ))

    stack.enter_context(patch.object(
        admin,
        "register_fingerprint",
        register_handler,
    ))

    print("\nCORE 1: SIGNED ADMIN AUTHENTICATION")

    challenge = send(
        main,
        "admin.begin",
        {},
    )["challenge"]

    token = send(
        main,
        "admin.complete",
        {
            "challenge": challenge,
            "fingerprint_id": 10,
        },
    )["session_token"]

    check(
        type(token) is str and len(token) == 64,
        "Actual signed admin session established",
    )

    before = request_count()

    mutation = prepare(
        "admin.register",
        {
            "session_token": token,
            "user_id": 201,
            "finger_slot": 2,
        },
    )

    catalog = prepare(
        "admin.catalog",
        {"session_token": token},
    )

    def worker(name, action, data):

        conn = None

        try:

            conn = sqlite3.connect(
                str(db_path),
                timeout=5,
            )

            if name == "second":

                second_started.set()

            result = execute(
                conn,
                action,
                data,
            )

            results[name] = result

            if name == "second":

                second_entered.set()

        except BaseException as exc:

            errors.append((name, repr(exc)))

        finally:

            if conn is not None:

                conn.close()

    print("\nCORE 2: CONCURRENT SIGNED REQUESTS")

    first = threading.Thread(
        target=worker,
        args=("first", "admin.register", mutation),
        daemon=True,
    )

    second = threading.Thread(
        target=worker,
        args=("second", "admin.catalog", catalog),
        daemon=True,
    )

    first.start()

    try:

        check(
            entered.wait(5),
            "First signed mutation entered transaction",
        )

        second.start()

        check(
            second_started.wait(5),
            "Second signed request started",
        )

        check(
            not second_entered.wait(0.25),
            "Concurrent catalog waits for active mutation",
        )

    finally:

        release.set()

        first.join(10)

        if second.ident is not None:

            second.join(10)

    check(
        not first.is_alive() and not second.is_alive(),
        "Both signed workers completed",
    )

    check(
        not errors,
        "No signed concurrency errors: " + repr(errors),
    )

    check(
        results["first"]["state"] == "queued",
        "Signed mutation committed successfully",
    )

    check(
        results["second"]["employees"] == [],
        "Concurrent signed catalog completed",
    )

    check(
        request_count() == before + 2,
        "Both signed requests recorded exactly once",
    )

    check(
        main.execute(
            "SELECT COUNT(*) FROM wccr_core_probe"
        ).fetchone()[0] == 1,
        "Mutation persisted exactly once",
    )

    print("\nCORE 3: SIGNED REPLAY ISOLATION")

    rejected(
        lambda: execute(
            main,
            "admin.register",
            mutation,
        ),
        "Concurrent mutation replay rejected",
    )

    check(
        request_count() == before + 2,
        "Replay creates no additional request",
    )

    send(
        main,
        "admin.catalog",
        {"session_token": token},
    )

    print("PASS: Replay preserves valid admin session")

    print("\nCORE 4: SIGNED COMMIT FAILURE")

    main.execute(
        "CREATE TABLE core_parent(id INTEGER PRIMARY KEY)"
    )

    main.execute("""
        CREATE TABLE core_child(
            id INTEGER PRIMARY KEY,
            parent_id INTEGER REFERENCES core_parent(id)
            DEFERRABLE INITIALLY DEFERRED
        )
    """)

    main.commit()

    mode["block"] = False
    mode["fail_commit"] = True

    before_failure = request_count()

    rejected(
        lambda: send(
            main,
            "admin.register",
            {
                "session_token": token,
                "user_id": 201,
                "finger_slot": 2,
            },
        ),
        "Signed mutation commit failure rejected",
    )

    check(
        not main.in_transaction,
        "Failed signed transaction closed",
    )

    check(
        request_count() == before_failure,
        "Failed signed request record rolled back",
    )

    check(
        main.execute(
            "SELECT COUNT(*) FROM wccr_core_probe"
        ).fetchone()[0] == 1,
        "Failed signed mutation rolled back",
    )

    check(
        main.execute(
            "SELECT COUNT(*) FROM core_child"
        ).fetchone()[0] == 0,
        "Deferred foreign key mutation rolled back",
    )

    rejected(
        lambda: send(
            main,
            "admin.catalog",
            {"session_token": token},
        ),
        "Failed commit invalidates admin token",
    )

    print("\nCORE 5: REAUTHENTICATION")

    mode["fail_commit"] = False

    challenge = send(
        main,
        "admin.begin",
        {},
    )["challenge"]

    new_token = send(
        main,
        "admin.complete",
        {
            "challenge": challenge,
            "fingerprint_id": 10,
        },
    )["session_token"]

    check(
        new_token != token,
        "Fresh administrative session created",
    )

    result = send(
        main,
        "admin.close",
        {"session_token": new_token},
    )

    check(
        result == {"closed": True},
        "Signed close contract preserved",
    )

print("\nCORE 6: FINAL INTEGRITY")

check(
    guard_class._transaction is actual_transaction,
    "Production transaction guard unchanged",
)

check(
    main.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0] == "ok",
    "SQLite integrity",
)

check(
    main.execute(
        "PRAGMA foreign_key_check"
    ).fetchall() == [],
    "SQLite foreign key integrity",
)

main.close()
original_db.close()

for path, expected in protected.items():

    check(
        sha(path) == expected,
        "Production unchanged: " + path.name,
    )

check(
    sha(candidate) == candidate_hash,
    "Final HTTP candidate unchanged",
)

check(
    sha(fixture) == fixture_hash,
    "Previous signed fixture unchanged",
)

print("=" * 76)
print("REAL ECDSA AUTHORIZATION: PASS")
print("ACTUAL TRANSACTION GUARD: PASS")
print("CONCURRENT SIGNED REQUESTS: PASS")
print("SIGNED REPLAY ISOLATION: PASS")
print("SIGNED COMMIT FAILURE: PASS")
print("ADMIN TOKEN INVALIDATION: PASS")
print("REAUTHENTICATION: PASS")
print("PRODUCTION INTEGRITY: PASS")
print("KEY, POLICY, IDENTITY AND HANDLERS: CONTROLLED FIXTURES")
print("RESULT: STEP 24.7G.1 PASS")
print("=" * 76)