"""WCCR V37 staged real-table mobile attendance adapter.

Not registered as a Flask route.
No production database migration.
The caller must authenticate session, signature, device,
geofence and biometric authorization before invoking this module.

Offline event timestamps and automatic midnight recovery are
not implemented here. Previous-day shifts fail closed.
"""

import sqlite3
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from mobile_api.mobile_clock_atomic_v37 import execute_atomic


class MobileShiftError(ValueError):
    def __init__(self, message, status=409):
        super().__init__(message)
        self.status = status


def _utc_now():
    return datetime.now(timezone.utc)


def _as_utc(value):
    if not isinstance(value, str) or not value:
        raise MobileShiftError("Invalid shift timestamp", 500)
    try:
        parsed = datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )
    except ValueError as exc:
        raise MobileShiftError(
            "Invalid shift timestamp", 500
        ) from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _same_la_day(started_at, now):
    la = ZoneInfo("America/Los_Angeles")
    return (
        _as_utc(started_at).astimezone(la).date()
        == now.astimezone(la).date()
    )


def _active_pause(conn, shift_id):
    rows = conn.execute(
        "SELECT event_type FROM employee_time_events "
        "WHERE shift_id=? ORDER BY id",
        (shift_id,),
    ).fetchall()
    active = None
    for (kind,) in rows:
        if kind in ("LUNCH_START", "BREAK_START"):
            active = kind.split("_")[0]
        elif kind in ("LUNCH_END", "BREAK_END"):
            active = None
    return active


def _open_shift(conn, user_id):
    rows = conn.execute(
        "SELECT id, started_at, status, requires_review "
        "FROM employee_time_shifts "
        "WHERE user_id=? AND ended_at IS NULL "
        "ORDER BY id DESC LIMIT 2",
        (user_id,),
    ).fetchall()
    if len(rows) > 1:
        raise MobileShiftError(
            "Multiple open shifts require admin review", 409
        )
    return rows[0] if rows else None


def _record_event(conn, shift_id, user_id, kind, when):
    conn.execute(
        "INSERT INTO employee_time_events "
        "(shift_id,user_id,event_type,occurred_at,note) "
        "VALUES (?,?,?,?,NULL)",
        (shift_id, user_id, kind, when),
    )


def _apply_attendance(conn, user_id, action, now, auto_lunch):
    stamp = now.isoformat()
    existing = _open_shift(conn, user_id)

    if action == "in":
        if existing:
            shift_id, started, status, review = existing
            if not _same_la_day(started, now):
                raise MobileShiftError(
                    "Previous-day shift requires review", 409
                )
            if review or status == "pending_review":
                raise MobileShiftError(
                    "Shift requires admin review", 409
                )
            # Existing shift is not a new Clock In.
            # No duplicate LOGIN event is written.
            return {
                "success": True,
                "action": "in",
                "shift_id": shift_id,
                "already_open": True,
            }

        cursor = conn.execute(
            "INSERT INTO employee_time_shifts "
            "(user_id,started_at,ended_at,status,"
            "requires_review,auto_lunch_enabled,created_at) "
            "VALUES (?,?,NULL,'open',0,?,?)",
            (user_id, stamp, int(bool(auto_lunch)), stamp),
        )
        shift_id = cursor.lastrowid
        _record_event(conn, shift_id, user_id, "LOGIN", stamp)
        return {
            "success": True,
            "action": "in",
            "shift_id": shift_id,
            "already_open": False,
        }

    if action == "out":
        if not existing:
            raise MobileShiftError("No open shift", 409)

        shift_id, started, status, review = existing

        if not _same_la_day(started, now):
            raise MobileShiftError(
                "Previous-day shift requires review", 409
            )

        pause = _active_pause(conn, shift_id)
        needs_review = bool(review) or pause is not None

        result = conn.execute(
            "UPDATE employee_time_shifts "
            "SET ended_at=?,status=?,requires_review=? "
            "WHERE id=? AND user_id=? AND ended_at IS NULL",
            (
                stamp,
                "pending_review" if needs_review else "closed",
                int(needs_review),
                shift_id,
                user_id,
            ),
        )

        if result.rowcount != 1:
            raise MobileShiftError(
                "Shift changed concurrently", 409
            )

        if pause:
            conn.execute(
                "INSERT INTO employee_time_events "
                "(shift_id,user_id,event_type,occurred_at,note) "
                "VALUES (?,?,?,?,?)",
                (
                    shift_id,
                    user_id,
                    "PAUSE_UNCLOSED",
                    stamp,
                    "Unclosed " + pause + " at End Shift",
                ),
            )

        _record_event(
            conn, shift_id, user_id, "END_SHIFT", stamp
        )

        return {
            "success": True,
            "action": "out",
            "shift_id": shift_id,
            "requires_review": needs_review,
        }

    raise MobileShiftError("Invalid action", 400)


def execute_mobile_shift(
    conn, *,
    operation_id,
    user_id,
    device_id,
    action,
    request_hash,
    auto_lunch=False,
):
    """Caller must complete all authorization checks first.

    Uses the atomic operation journal and attendance tables
    through the same SQLite connection.
    """

    if type(user_id) is not int or user_id <= 0:
        raise MobileShiftError("Invalid employee", 400)

    if type(auto_lunch) is not bool:
        raise MobileShiftError("Invalid lunch setting", 400)

    if action not in ("in", "out"):
        raise MobileShiftError("Invalid action", 400)

    now = _utc_now()

    def attendance_callback(transaction):
        return _apply_attendance(
            transaction, user_id, action, now, auto_lunch
        )

    return execute_atomic(
        conn,
        operation_id=operation_id,
        user_id=user_id,
        device_id=device_id,
        action=action,
        request_hash=request_hash,
        attendance_callback=attendance_callback,
    )
