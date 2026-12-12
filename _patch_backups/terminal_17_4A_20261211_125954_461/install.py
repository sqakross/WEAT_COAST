import sys
import hashlib
import sqlite3
import inspect
from pathlib import Path
from unittest.mock import patch

root = Path(sys.argv[1])
backup = Path(sys.argv[2])
sys.path.insert(0, str(root))
sys.dont_write_bytecode = True

target = root / "services/terminal_attendance_v1.py"

protected = {
    "services/terminal_storage_v1.py":
        "F9FDF6E06F8648CADD47933855BDC3F664942E405915F645A433BEB1D95804E5",
    "services/terminal_employee_delete_attendance_v1.py":
        "55CE7F5E506C073E541FE2D0B3D5C2CD7160E38D7F86FBD80B13399C4D2C68EF",
    "mobile_api/mobile_clock_attendance_adapter_v37.py":
        "03703CF9C8237E5C4C6A4FBF6F7ABA34602F6621380F92852B712E0332324083",
    "services/terminal_maintenance_http_v1.py":
        "04FA65A1AD5057E343938612287F74BA3C2E23A792DBE3D179D0DE3A905C97E2",
    "services/terminal_employee_delete_router_v1.py":
        "32A4835147D70C1696B59F7BE452BB6F5D0B212A674C0EF9CEDD8D12FE0BBEF3",
}

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()

def check(condition, message):
    if not condition:
        raise RuntimeError(message)
    print("PASS:", message)

source = '''"""Internal fingerprint attendance transaction service.

Not an HTTP authorization boundary.
Caller must authenticate the signed terminal request,
validate scanner identity and consume replay protection
inside the same write transaction.
"""

import sqlite3

from services.terminal_storage_v1 import resolve_fingerprint

from services.terminal_employee_delete_attendance_v1 import (
    require_employee_attendance_allowed,
)

from mobile_api.mobile_clock_attendance_adapter_v37 import (
    clock_in,
    clock_out,
)


class TerminalAttendanceError(ValueError):
    pass


def execute_attendance(
    db, *,
    terminal_uid,
    fingerprint_id,
    action,
    expected_shift_id=None,
    authorize,
):
    if not isinstance(db, sqlite3.Connection):
        raise TerminalAttendanceError("SQLite connection required")

    if not db.in_transaction:
        raise TerminalAttendanceError("Active transaction required")

    if db.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
        raise TerminalAttendanceError("Foreign keys required")

    if db.execute("PRAGMA recursive_triggers").fetchone()[0] != 1:
        raise TerminalAttendanceError("Recursive triggers required")

    if type(terminal_uid) is not str or not terminal_uid.strip():
        raise TerminalAttendanceError("Invalid terminal identity")

    if type(fingerprint_id) is not int:
        raise TerminalAttendanceError("Invalid fingerprint")

    if not 1 <= fingerprint_id <= 65534:
        raise TerminalAttendanceError("Invalid fingerprint")

    if action not in ("in", "out"):
        raise TerminalAttendanceError("Invalid attendance action")

    if action == "in":
        if expected_shift_id is not None:
            raise TerminalAttendanceError("Unexpected shift ID")
    else:
        if (
            type(expected_shift_id) is not int
            or expected_shift_id < 1
        ):
            raise TerminalAttendanceError("Expected shift ID required")

    if not callable(authorize):
        raise TerminalAttendanceError("Authorization required")

    db.execute("SAVEPOINT terminal_attendance_v1")

    try:
        user_id = resolve_fingerprint(
            db, terminal_uid, fingerprint_id
        )

        if type(user_id) is not int or user_id < 1:
            raise TerminalAttendanceError(
                "Fingerprint unavailable. Contact administrator."
            )

        require_employee_attendance_allowed(
            db, user_id=user_id
        )

        if authorize(
            db,
            terminal_uid=terminal_uid,
            fingerprint_id=fingerprint_id,
            user_id=user_id,
            action=action,
        ) is not True:
            raise TerminalAttendanceError("Attendance unauthorized")

        policy = db.execute(
            "SELECT employee_auto_lunch_enabled "
            "FROM user WHERE id=?",
            (user_id,),
        ).fetchone()

        if policy is None or policy[0] not in (0, 1):
            raise TerminalAttendanceError(
                "Employee attendance policy unavailable"
            )

        if action == "in":
            result = clock_in(
                db,
                user_id=user_id,
                auto_lunch_enabled=bool(policy[0]),
                verified_eligible=True,
                verified_authorized=True,
            )
        else:
            result = clock_out(
                db,
                user_id=user_id,
                expected_shift_id=expected_shift_id,
                verified_eligible=True,
                verified_authorized=True,
            )

        if not isinstance(result, dict):
            raise TerminalAttendanceError("Invalid attendance result")

        if result.get("action") != action:
            raise TerminalAttendanceError("Attendance action mismatch")

        response = dict(result)
        response["user_id"] = user_id

    except BaseException:
        db.execute("ROLLBACK TO terminal_attendance_v1")
        db.execute("RELEASE terminal_attendance_v1")
        raise

    else:
        db.execute("RELEASE terminal_attendance_v1")
        return response
'''

installed = False

print("=" * 80)
print("WCCR TERMINAL - STEP 17.4A")
print("FINGERPRINT ATTENDANCE TRANSACTION SERVICE")
print("MODE: SOURCE INSTALL + ISOLATED CONTRACT TEST")
print("=" * 80)

try:
    check(not target.exists(), "New service target absent")

    for relative, digest in protected.items():
        check(
            sha(root / relative) == digest,
            "Checkpoint: " + relative
        )

    namespace = {}

    exec(
        compile(source, str(target), "exec"),
        namespace
    )

    check(True, "Candidate syntax and real imports")

    execute = namespace["execute_attendance"]

    inspect.signature(namespace["resolve_fingerprint"]).bind(
        None, "terminal1", 8
    )

    inspect.signature(namespace["clock_in"]).bind(
        None,
        user_id=10,
        auto_lunch_enabled=True,
        verified_eligible=True,
        verified_authorized=True,
    )

    inspect.signature(namespace["clock_out"]).bind(
        None,
        user_id=10,
        expected_shift_id=100,
        verified_eligible=True,
        verified_authorized=True,
    )

    check(True, "Existing attendance adapter contracts")

    db = sqlite3.connect(":memory:")

    try:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA recursive_triggers=ON")

        db.executescript("""
            CREATE TABLE user (
                id INTEGER PRIMARY KEY,
                employee_auto_lunch_enabled INTEGER
            );

            INSERT INTO user VALUES (10,1),(20,0);

            CREATE TABLE test_events (
                user_id INTEGER,
                action TEXT
            );
        """)

        db.execute("BEGIN IMMEDIATE")

        calls = []

        def resolve(connection, terminal_uid, fingerprint_id):
            check(connection is db, "Original resolver transaction")
            return {8:10, 9:20}.get(fingerprint_id)

        def guard(connection, *, user_id):
            check(connection is db, "Original guard transaction")
            calls.append(("guard", user_id))

        def authorize(connection, **kwargs):
            check(connection is db, "Original authorization transaction")
            calls.append(("authorize", kwargs["user_id"]))
            return True

        def adapter_in(connection, **kwargs):
            check(connection is db, "Original Clock In transaction")

            check(
                kwargs["verified_eligible"] is True
                and kwargs["verified_authorized"] is True,
                "Verified adapter authorization"
            )

            calls.append(("in", kwargs["user_id"]))

            connection.execute(
                "INSERT INTO test_events VALUES (?,?)",
                (kwargs["user_id"], "in")
            )

            return {
                "action": "in",
                "shift_id": 100,
                "auto_lunch": kwargs["auto_lunch_enabled"],
            }

        def adapter_out(connection, **kwargs):
            check(connection is db, "Original Clock Out transaction")

            check(
                kwargs["expected_shift_id"] == 100,
                "Expected shift forwarded"
            )

            calls.append(("out", kwargs["user_id"]))

            connection.execute(
                "INSERT INTO test_events VALUES (?,?)",
                (kwargs["user_id"], "out")
            )

            return {
                "action": "out",
                "shift_id": 100,
            }

        def run(**overrides):
            arguments = {
                "terminal_uid": "terminal1",
                "fingerprint_id": 8,
                "action": "in",
                "authorize": authorize,
            }

            arguments.update(overrides)
            return execute(db, **arguments)

        def count():
            return db.execute(
                "SELECT COUNT(*) FROM test_events"
            ).fetchone()[0]

        def reject(message, **overrides):
            before = count()

            try:
                run(**overrides)
            except ValueError:
                check(True, message)
            else:
                raise RuntimeError(
                    "Unexpected authorization: " + message
                )

            check(count() == before, "No attendance write")

        namespace.update({
            "resolve_fingerprint": resolve,
            "require_employee_attendance_allowed": guard,
            "clock_in": adapter_in,
            "clock_out": adapter_out,
        })

        result = run()

        check(
            result["user_id"] == 10
            and result["shift_id"] == 100
            and result["auto_lunch"] is True,
            "Clock In result and Auto Lunch policy"
        )

        check(
            calls == [
                ("guard",10),
                ("authorize",10),
                ("in",10),
            ],
            "Guard and authorization precede attendance"
        )

        result = run(
            action="out",
            expected_shift_id=100
        )

        check(
            result["user_id"] == 10
            and result["action"] == "out",
            "Clock Out result"
        )

        result = run(fingerprint_id=9)

        check(
            result["user_id"] == 20
            and result["auto_lunch"] is False,
            "Independent employee policy"
        )

        reject("Unknown fingerprint rejected", fingerprint_id=99)
        reject("Boolean fingerprint rejected", fingerprint_id=True)
        reject("Invalid fingerprint rejected", fingerprint_id=0)
        reject("Invalid terminal rejected", terminal_uid="")
        reject("Invalid action rejected", action="toggle")
        reject("Missing shift rejected", action="out")

        reject(
            "Invalid shift rejected",
            action="out",
            expected_shift_id=True,
        )

        reject(
            "Unexpected shift rejected",
            expected_shift_id=100,
        )

        reject(
            "Denied authorization rejected",
            authorize=lambda *a, **k: False,
        )

        reject(
            "Non-boolean authorization rejected",
            authorize=lambda *a, **k: 1,
        )

        def blocked(connection, *, user_id):
            raise ValueError("Fingerprint maintenance in progress")

        namespace[
            "require_employee_attendance_allowed"
        ] = blocked

        reject("Maintenance guard blocks Clock In")

        reject(
            "Maintenance guard blocks Clock Out",
            action="out",
            expected_shift_id=100,
        )

        namespace[
            "require_employee_attendance_allowed"
        ] = guard

        def failing_adapter(connection, **kwargs):
            connection.execute(
                "INSERT INTO test_events VALUES (10,'in')"
            )
            raise ValueError("Injected attendance failure")

        namespace["clock_in"] = failing_adapter

        reject("Partial attendance write rolled back")

        namespace["clock_in"] = adapter_in

        check(
            db.in_transaction,
            "Service does not commit caller transaction"
        )

        check(count() == 3, "Only successful operations retained")

        db.rollback()

        check(count() == 0, "Caller rollback removes all writes")

        reject("Missing transaction rejected")

    finally:
        db.close()

    payload = source.encode("utf-8")

    staged = backup / target.name
    staged.write_bytes(payload)

    check(
        staged.read_bytes() == payload,
        "Staged service verified"
    )

    for relative, digest in protected.items():
        check(
            sha(root / relative) == digest,
            "Protected source unchanged: " + relative
        )

    with target.open("xb") as output:
        installed = True
        output.write(payload)

    check(
        target.read_bytes() == payload,
        "Installed service verified"
    )

    compile(target.read_bytes(), str(target), "exec")

    check(True, "Installed Python syntax")

    print("INSTALLED:", target)
    print("SHA256:", sha(target))
    print("SERVICE CONTRACT TEST: PASS")
    print("REAL ATTENDANCE WRITE TEST: NOT RUN")
    print("SIGNED HTTP INTEGRATION: NO")
    print("PRODUCTION DATABASE MODIFIED: NO")
    print("PRODUCTION MIGRATION APPLIED: NO")
    print("ERP RESTART REQUIRED: NO")
    print("RESULT: PASS")

except BaseException as error:
    if installed and target.exists():
        target.unlink()
        print("ROLLBACK: New service removed")

    print("FAIL:", repr(error))
    print("RESULT: FAIL")
    sys.exit(1)
