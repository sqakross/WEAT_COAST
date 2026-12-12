"""Internal fingerprint attendance transaction service.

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
