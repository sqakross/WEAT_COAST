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



    print("=" * 76)
    print("WCCR TERMINAL - STEP 24.9A.1")
    print("MODE: REAL ECDSA + ACTUAL TRANSACTION GUARD")
    print("=" * 76)

    check(
        candidate_hash ==
        "D60D878035DAC2A8DB4AEB714424831F81"
        "D4E8FEC9F8F171B5B353439988FF85",
        "Exact activity candidate",
    )

    check(
        admin.ACTIONS["admin.activity"]
        == "ADMIN_ACTIVITY",
        "Distinct activity action",
    )

    # Use deterministic time for administrative
    # inactivity only. The signed authorization
    # retains its original verified time fixture.

    idle_clock = [1000.0]

    sessions._clock = lambda: idle_clock[0]

    print("\nCORE 1: REAL SIGNED ADMIN ACTIVITY")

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
        len(sessions._sessions) == 1,
        "Exactly one authenticated session",
    )

    uid = next(iter(sessions._sessions))

    def deadline():

        return sessions._sessions[uid][
            "idle_expires"
        ]

    def activity():

        return send(
            main,
            "admin.activity",
            {"session_token": token},
        )

    def catalog():

        return send(
            main,
            "admin.catalog",
            {"session_token": token},
        )

    check(
        deadline() == 1030.0,
        "Initial signed session timeout: 30 seconds",
    )

    idle_clock[0] = 1020.0

    catalog()

    check(
        deadline() == 1030.0,
        "Signed catalog does not extend timeout",
    )

    before = request_count()

    result = activity()

    check(
        result == {
            "active": True,
            "idle_timeout": 30,
        },
        "Actual signed activity accepted",
    )

    check(
        deadline() == 1050.0,
        "Signed activity refreshes timeout",
    )

    check(
        request_count() == before + 1,
        "Signed activity request persisted",
    )

    print("\nCORE 2: REPLAY AND PAYLOAD PROTECTION")

    idle_clock[0] = 1025.0

    data = prepare(
        "admin.activity",
        {"session_token": token},
    )

    execute(
        main,
        "admin.activity",
        data,
    )

    check(
        deadline() == 1055.0,
        "Second genuine activity accepted",
    )

    before = request_count()

    idle_clock[0] = 1030.0

    rejected(
        lambda: execute(
            main,
            "admin.activity",
            data,
        ),
        "Exact signed activity replay rejected",
    )

    check(
        request_count() == before,
        "Replay did not create request record",
    )

    check(
        deadline() == 1055.0,
        "Replay did not refresh timeout",
    )

    modified = prepare(
        "admin.activity",
        {"session_token": token},
    )

    modified["payload"] = admin.canonical_bytes(
        "admin.activity",
        {"session_token": "b" * 64},
    )

    rejected(
        lambda: service.execute(
            main,
            modified,
            "admin.activity",
        ),
        "Modified signed activity payload rejected",
    )

    check(
        deadline() == 1055.0,
        "Modified payload did not refresh timeout",
    )

    rejected(
        lambda: send(
            main,
            "admin.activity",
            {"session_token": "c" * 64},
        ),
        "Valid signature with foreign admin token rejected",
    )

    check(
        deadline() == 1055.0,
        "Foreign token preserved genuine session",
    )

    check(
        not main.in_transaction,
        "Rejected requests leave no transaction",
    )

    print("\nCORE 3: EXACT INACTIVITY EXPIRATION")

    idle_clock[0] = 1054.0

    catalog()

    check(
        deadline() == 1055.0,
        "Background catalog cannot prevent expiration",
    )

    idle_clock[0] = 1055.0

    rejected(
        activity,
        "Signed activity at exact expiration rejected",
    )

    rejected(
        catalog,
        "Expired signed catalog rejected",
    )

    check(
        uid not in sessions._sessions,
        "Expired session removed",
    )

    print("\nCORE 4: REAUTHENTICATION AND PERMISSION")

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
        deadline() == 1085.0,
        "Reauthentication creates fresh timeout",
    )

    activity()

    allowed.remove(101)

    rejected(
        activity,
        "Revoked administrator cannot refresh session",
    )

    allowed.add(101)

    check(
        uid not in sessions._sessions,
        "Revoked administrator session invalidated",
    )

    print("\nCORE 5: ACTUAL COMMIT FAILURE")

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

    main.execute("""
        CREATE TABLE activity_parent(
            id INTEGER PRIMARY KEY
        )
    """)

    main.execute("""
        CREATE TABLE activity_child(
            id INTEGER PRIMARY KEY,
            parent_id INTEGER NOT NULL,
            FOREIGN KEY(parent_id)
                REFERENCES activity_parent(id)
                DEFERRABLE INITIALLY DEFERRED
        )
    """)

    main.commit()

    actual_authorize = sessions.authorize

    def authorize_with_commit_failure(
        connection,
        **kwargs,
    ):

        result = actual_authorize(
            connection,
            **kwargs,
        )

        if kwargs.get("activity") is True:

            connection.execute("""
                INSERT INTO activity_child
                    (id, parent_id)
                VALUES (1, 999)
            """)

            check(
                connection.in_transaction,
                "Deferred failure injected inside actual transaction",
            )

        return result

    before = request_count()

    idle_clock[0] += 5.0

    with patch.object(
        sessions,
        "authorize",
        side_effect=authorize_with_commit_failure,
    ):

        rejected(
            activity,
            "Actual deferred commit failure rejected",
        )

    check(
        uid not in sessions._sessions,
        "Failed commit invalidates refreshed session",
    )

    check(
        request_count() == before,
        "Failed activity request rolled back",
    )

    check(
        main.execute(
            "SELECT COUNT(*) FROM activity_child"
        ).fetchone()[0] == 0,
        "Deferred failure row rolled back",
    )

    check(
        not main.in_transaction,
        "Actual guard completed rollback",
    )

    print("\nCORE 6: FINAL INTEGRITY")

    check(
        main.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0] == "ok",
        "Isolated SQLite integrity",
    )

    check(
        not main.execute(
            "PRAGMA foreign_key_check"
        ).fetchall(),
        "Isolated foreign key integrity",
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
    "Activity candidate unchanged",
)

check(
    sha(fixture) == fixture_hash,
    "ECDSA fixture unchanged",
)

print("=" * 76)
print("REAL ECDSA ACTIVITY: PASS")
print("SIGNED REPLAY PROTECTION: PASS")
print("EXACT 30 SECOND TIMEOUT: PASS")
print("PERMISSION REVOCATION: PASS")
print("ACTUAL TRANSACTION ROLLBACK: PASS")
print("PRODUCTION SOURCE PROTECTION: PASS")
print("RESULT: STEP 24.9A.1 PASS")
print("=" * 76)
