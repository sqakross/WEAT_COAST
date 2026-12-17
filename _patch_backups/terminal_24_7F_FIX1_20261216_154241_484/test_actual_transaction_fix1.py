import ast
import hashlib
import importlib.util
import inspect
import sqlite3
import sys
import threading

from pathlib import Path
from unittest.mock import patch

root = Path(sys.argv[1])
candidate = Path(sys.argv[2])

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

expected = (
    "A1D64CA90EE797EB5303A4517006BF4A27"
    "E615763BA4719EA38A385F8D70508F"
)

check(
    sha(candidate) == expected,
    "Exact final HTTP checkpoint",
)

from services import terminal_session_runtime_guard_v1 as runtime
from services import terminal_session_authorization_v1 as authorization
from services import terminal_session_service_v1 as session_service
from services import terminal_session_policy_v1 as policy
from services import terminal_admin_session_binding_v1 as binding

guard_class = runtime.GuardedTerminalSessionAuthorization

check(
    sha(Path(runtime.__file__))
    == "307F634C73A715315580D618B115F0CFF69C6F8DF437FC4DAD62C87B3CF14616",
    "Exact production runtime guard",
)

check(
    sha(Path(authorization.__file__))
    == "C14BA5F126773EFB465DF8F34819BE0B9807CDB582D0CD6EDA5A16105C77B712",
    "Exact production authorization",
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
    admin.GuardedTerminalSessionAuthorization
    is guard_class,
    "Actual production guard selected",
)

# No replacement of the transaction implementation.

transaction = guard_class._transaction

print("ACTUAL TRANSACTION IMPLEMENTATION:")
print(inspect.getsource(transaction))

parent_transaction = super(
    runtime._RuntimePolicyGuard,
    guard_class,
)._transaction

print("ACTUAL PARENT TRANSACTION:")
print(inspect.getsource(parent_transaction))

db = sqlite3.connect(":memory:")

db.execute("PRAGMA foreign_keys=ON")

db.execute(
    "CREATE TABLE mutation_test("
    "id INTEGER PRIMARY KEY,"
    "value TEXT NOT NULL)"
)

db.commit()

check(
    db.execute("PRAGMA database_list").fetchone()[2] == "",
    "Memory database only",
)


class PolicyFixture:

    def __init__(self, conn, *, authorize):

        check(
            conn is db,
            "Policy fixture uses isolated connection",
        )

    def reconcile_disabled_trust(self):

        return None


guard = guard_class(db)


def count():

    return db.execute(
        "SELECT COUNT(*) FROM mutation_test"
    ).fetchone()[0]


def insert(value):

    check(
        db.in_transaction,
        "Actual SQLite transaction active",
    )

    db.execute(
        "INSERT INTO mutation_test(value) VALUES (?)",
        (value,),
    )

    return {"value": value}


class InjectedFailure(RuntimeError):

    pass


def fail_operation():

    insert("must_rollback")

    raise InjectedFailure("Intentional rollback")


def rejected(callback, label):

    try:

        callback()

    except InjectedFailure:

        print("PASS:", label)

    else:

        raise AssertionError(label)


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

    print("\nCORE 1: ACTUAL TRANSACTION COMMIT")

    result = guard._transaction(
        lambda: insert("committed")
    )

    check(
        result == {"value": "committed"},
        "Original transaction result preserved",
    )

    check(
        count() == 1,
        "Actual SQLite commit persisted",
    )

    check(
        not db.in_transaction,
        "No transaction leaked after commit",
    )

    print("\nCORE 2: ACTUAL TRANSACTION ROLLBACK")

    rejected(
        lambda: guard._transaction(fail_operation),
        "Injected operation failure propagated",
    )

    check(
        count() == 1,
        "Actual SQLite rollback removed failed mutation",
    )

    check(
        not db.in_transaction,
        "No transaction leaked after rollback",
    )

    print("\nCORE 3: DEFERRED FOREIGN KEY COMMIT FAILURE")

    db.execute(
        "CREATE TABLE parent(id INTEGER PRIMARY KEY)"
    )

    db.execute(
        "CREATE TABLE child("
        "id INTEGER PRIMARY KEY,"
        "parent_id INTEGER NOT NULL,"
        "FOREIGN KEY(parent_id) REFERENCES parent(id)"
        " DEFERRABLE INITIALLY DEFERRED)"
    )

    db.commit()

    commit_probe = {"operation_completed": False}

    def invalid_commit():

        insert("failed_commit")

        db.execute(
            "INSERT INTO child VALUES (1,999)"
        )

        check(
            db.in_transaction,
            "Deferred constraint remains inside transaction",
        )

        check(
            db.execute(
                "PRAGMA foreign_key_check"
            ).fetchall() != [],
            "Deferred foreign key violation exists before commit",
        )

        commit_probe["operation_completed"] = True

        return {"state": "operation_completed"}

    try:

        guard._transaction(invalid_commit)

    except admin.crypto.SessionRejected as exc:

        check(
            commit_probe["operation_completed"] is True,
            "Operation completed before commit rejection",
        )

        check(
            str(exc) == "Terminal session unavailable",
            "Exact production exception contract",
        )

        check(
            not db.in_transaction,
            "Production guard rolled back failed commit",
        )

        print("PASS: Actual commit failure safely translated")

    else:

        raise AssertionError(
            "Invalid foreign key commit accepted"
        )

    check(
        count() == 1,
        "Commit failure rolled back earlier mutation",
    )

    check(
        db.execute(
            "SELECT COUNT(*) FROM child"
        ).fetchone()[0] == 0,
        "Invalid child row rolled back",
    )

    check(
        not db.in_transaction,
        "No transaction leaked after failed commit",
    )

    print("\nCORE 4: TRANSACTION RECOVERY")

    guard._transaction(
        lambda: insert("after_rollback")
    )

    check(
        count() == 2,
        "Connection remains usable after rollback",
    )

    check(
        not db.in_transaction,
        "Recovery transaction committed",
    )

print("\nCORE 5: ADMIN SESSION LOCK SERIALIZATION")

sessions = binding.BoundAdminSessions()

entered = threading.Event()
release = threading.Event()
second_attempt = threading.Event()
second_entered = threading.Event()

errors = []
order = []


def first_worker():

    try:

        with sessions._lock:

            order.append("first_enter")
            entered.set()

            if not release.wait(5):

                raise RuntimeError(
                    "First worker release timeout"
                )

            order.append("first_exit")

    except BaseException as exc:

        errors.append(repr(exc))


def second_worker():

    try:

        if not entered.wait(5):

            raise RuntimeError(
                "First worker entry timeout"
            )

        second_attempt.set()

        with sessions._lock:

            order.append("second_enter")
            second_entered.set()

    except BaseException as exc:

        errors.append(repr(exc))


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
        second_attempt.wait(5),
        "Concurrent lock acquisition attempted",
    )

    check(
        not second_entered.wait(0.2),
        "Second worker blocked by session lock",
    )

finally:

    release.set()

    first.join(5)
    second.join(5)

check(
    not first.is_alive()
    and not second.is_alive(),
    "Both workers completed",
)

check(
    errors == [],
    "No worker exceptions",
)

check(
    order == [
        "first_enter",
        "first_exit",
        "second_enter",
    ],
    "Session lock serializes concurrent access",
)

print("\nCORE 6: PRODUCTION INTEGRITY")

check(
    guard_class._transaction is transaction,
    "Actual transaction implementation unchanged",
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

for path, expected_hash in protected.items():

    check(
        sha(path) == expected_hash,
        "Production unchanged: " + path.name,
    )

check(
    sha(candidate) == expected,
    "Final HTTP candidate unchanged",
)

print("=" * 76)
print("ACTUAL TRANSACTION COMMIT: PASS")
print("ACTUAL TRANSACTION ROLLBACK: PASS")
print("ACTUAL COMMIT FAILURE: PASS")
print("TRANSACTION RECOVERY: PASS")
print("SESSION LOCK SERIALIZATION: PASS")
print("RUNTIME POLICY: CONTROLLED FIXTURE")
print("FULL CONCURRENT SIGNED REQUESTS: NOT TESTED")
print("PRODUCTION INTEGRITY: PASS")
print("RESULT: STEP 24.7F FIX1 PASS")
print("=" * 76)