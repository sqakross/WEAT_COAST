import ast
import hashlib
import importlib.util
import inspect
import sqlite3
import sys
import threading
import time

from pathlib import Path
from unittest.mock import patch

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
    path: sha(path)
    for path in (root / "services").glob("terminal_*.py")
}

candidate_hash = sha(candidate)
fixture_hash = sha(fixture)

check(
    candidate_hash ==
    "A1D64CA90EE797EB5303A4517006BF4A27E615763BA4719EA38A385F8D70508F",
    "Exact final HTTP candidate",
)

from services import terminal_session_runtime_guard_v1 as runtime
from services import terminal_session_policy_v1 as policy
from services import terminal_session_crypto_v1 as crypto
from services import terminal_admin_session_binding_v1 as binding

guard_class = runtime.GuardedTerminalSessionAuthorization
original_transaction = guard_class._transaction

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
    "Actual transaction guard selected",
)

source = fixture.read_text(encoding="utf-8-sig")
tree = ast.parse(source)

# Locate the actual signed request helper.
# Fail closed rather than inventing a signing contract.

helpers = [
    node for node in ast.walk(tree)
    if isinstance(node, ast.FunctionDef)
    and node.name == "send"
]

check(
    len(helpers) == 1,
    "Unique existing ECDSA request helper",
)

helper = helpers[0]

print("\nSIGNED REQUEST HELPER:")
print(ast.get_source_segment(source, helper))

# Inspect the verified fixture before reusing it.
# Its original transaction wrapper must not be reused.

transaction_nodes = [
    node for node in ast.walk(tree)
    if isinstance(node, ast.FunctionDef)
    and node.name == "_transaction"
]

print("\nFIXTURE TRANSACTION DEFINITIONS:")

for node in transaction_nodes:

    print(ast.get_source_segment(source, node))

# Build an isolated concurrency database.

test_db = stage / "concurrent_core.sqlite3"

check(
    not test_db.exists(),
    "Fresh isolated concurrency database",
)

db = sqlite3.connect(str(test_db))

db.execute("PRAGMA journal_mode=WAL")
db.execute("PRAGMA foreign_keys=ON")

db.execute(
    "CREATE TABLE operation_probe("
    "id INTEGER PRIMARY KEY,"
    "request_name TEXT NOT NULL UNIQUE)"
)

db.commit()
db.close()

sessions = binding.BoundAdminSessions()

entered = threading.Event()
release = threading.Event()
second_started = threading.Event()
second_entered = threading.Event()

errors = []
results = []
sequence = []


class PolicyFixture:

    def __init__(self, conn, *, authorize):

        self.conn = conn

        actual_path = conn.execute(
            "PRAGMA database_list"
        ).fetchone()[2]

        if Path(actual_path).resolve() != test_db.resolve():

            raise AssertionError(
                "Unexpected database connection"
            )

    def reconcile_disabled_trust(self):

        return None


def connect():

    conn = sqlite3.connect(
        str(test_db),
        timeout=5,
    )

    conn.execute("PRAGMA foreign_keys=ON")

    return conn


def first_worker():

    conn = None

    try:

        conn = connect()

        guard = guard_class(conn)

        def operation():

            check(
                conn.in_transaction,
                "First actual SQLite transaction active",
            )

            conn.execute(
                "INSERT INTO operation_probe(request_name)"
                " VALUES ('first')"
            )

            sequence.append("first_operation")

            entered.set()

            if not release.wait(5):

                raise RuntimeError(
                    "First operation release timeout"
                )

            return "first"

        with sessions._lock:

            result = guard._transaction(operation)

            check(
                not conn.in_transaction,
                "First transaction committed",
            )

            sequence.append("first_commit")

            results.append(result)

    except BaseException as exc:

        errors.append(repr(exc))

    finally:

        if conn is not None:

            conn.close()


def second_worker():

    conn = None

    try:

        if not entered.wait(5):

            raise RuntimeError(
                "First operation did not start"
            )

        conn = connect()

        guard = guard_class(conn)

        second_started.set()

        def operation():

            second_entered.set()

            sequence.append("second_operation")

            check(
                conn.in_transaction,
                "Second actual SQLite transaction active",
            )

            count = conn.execute(
                "SELECT COUNT(*) FROM operation_probe"
                " WHERE request_name='first'"
            ).fetchone()[0]

            check(
                count == 1,
                "Second transaction sees committed first operation",
            )

            conn.execute(
                "INSERT INTO operation_probe(request_name)"
                " VALUES ('second')"
            )

            return "second"

        with sessions._lock:

            result = guard._transaction(operation)

            check(
                not conn.in_transaction,
                "Second transaction committed",
            )

            sequence.append("second_commit")

            results.append(result)

    except BaseException as exc:

        errors.append(repr(exc))

    finally:

        if conn is not None:

            conn.close()


with patch.object(
    policy,
    "GlobalSessionPolicyController",
    PolicyFixture,
), patch.object(
    policy,
    "require_enabled",
    return_value=1,
), patch.object(
    policy,
    "trust_enabled",
    return_value=True,
):

    print("\nCORE 1: CONCURRENT ACTUAL TRANSACTIONS")

    first = threading.Thread(
        target=first_worker,
        daemon=True,
    )

    second = threading.Thread(
        target=second_worker,
        daemon=True,
    )

    first.start()
    second.start()

    try:

        check(
            second_started.wait(5),
            "Second independent connection ready",
        )

        check(
            not second_entered.wait(0.25),
            "Second operation waits for first commit",
        )

    finally:

        release.set()

        first.join(10)
        second.join(10)

    check(
        not first.is_alive()
        and not second.is_alive(),
        "Concurrent workers completed",
    )

    check(
        not errors,
        "No concurrency exceptions: " + repr(errors),
    )

    check(
        sequence == [
            "first_operation",
            "first_commit",
            "second_operation",
            "second_commit",
        ],
        "Transaction execution and commit order preserved",
    )

    check(
        results == ["first", "second"],
        "Both transaction results returned",
    )

    print("\nCORE 2: CONCURRENT DATABASE INTEGRITY")

    db = connect()

    check(
        db.execute(
            "SELECT request_name FROM operation_probe"
            " ORDER BY id"
        ).fetchall() == [
            ("first",),
            ("second",),
        ],
        "Both committed operations persisted exactly once",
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

print("\nCORE 3: HTTP LOCK SCOPE")

method = admin.TransactionSafeAdminHttpService.execute

method_source = inspect.getsource(method)

print(method_source)

check(
    guard_class._transaction is original_transaction,
    "Actual transaction guard was not replaced",
)

for path, expected in protected.items():

    check(
        sha(path) == expected,
        "Production unchanged: " + path.name,
    )

check(
    sha(candidate) == candidate_hash,
    "Final HTTP candidate preserved",
)

check(
    sha(fixture) == fixture_hash,
    "Original ECDSA fixture preserved",
)

print("=" * 76)
print("CONCURRENT SQLITE TRANSACTIONS: PASS")
print("ACTUAL TRANSACTION GUARD: PASS")
print("SESSION LOCK SERIALIZATION: PASS")
print("ECDSA HELPER: INSPECTED")
print("RUNTIME POLICY: CONTROLLED FIXTURE")
print("CONCURRENT SIGNED HTTP EXECUTION: PENDING")
print("RESULT: STEP 24.7G TRANSACTION CORE PASS")
print("=" * 76)