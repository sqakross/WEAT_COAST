
"""WCCR Mobile V37 staged SQLite attendance adapter.

Not an authorization boundary. Caller must verify employee eligibility,
device, biometric proof, geofence and pause state before invocation.
This module does not register routes or open the production database.
"""
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

class AttendanceAdapterError(Exception):
    pass

def _now():
    return datetime.now(timezone.utc)

def _sql_time(value):
    return value.astimezone(timezone.utc).replace(
        tzinfo=None
    ).isoformat(sep=" ", timespec="microseconds")

def _parse_time(value):
    if isinstance(value, datetime):
        result = value
    else:
        result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if result.tzinfo is None:
        result = result.replace(tzinfo=timezone.utc)
    return result.astimezone(timezone.utc)

def _open_shift(conn, user_id):
    return conn.execute(
        """SELECT id, started_at, requires_review
           FROM employee_time_shifts
           WHERE user_id=? AND ended_at IS NULL
           ORDER BY id DESC LIMIT 1""",
        (user_id,)
    ).fetchone()

def clock_in(conn, *, user_id, auto_lunch_enabled,
             verified_eligible, verified_authorized):
    if verified_eligible is not True or verified_authorized is not True:
        raise AttendanceAdapterError("Authorization required")
    if not isinstance(user_id, int) or isinstance(user_id, bool) or user_id < 1:
        raise AttendanceAdapterError("Invalid user")
    if type(auto_lunch_enabled) is not bool:
        raise AttendanceAdapterError("Auto lunch snapshot required")

    current = _open_shift(conn, user_id)
    now = _now()
    if current is not None:
        started = _parse_time(current[1])
        la = ZoneInfo("America/Los_Angeles")
        if started.astimezone(la).date() != now.astimezone(la).date():
            raise AttendanceAdapterError(
                "Previous-day shift requires existing recovery policy"
            )
        return {
            "shift_id": current[0],
            "action": "in",
            "existing_shift": True,
            "event_created": False
        }

    # WCCR_AUTO_LUNCH_ATOMIC_SNAPSHOT_V1
    # Read authoritative policy inside the attendance transaction.
    if not conn.in_transaction:
        raise AttendanceAdapterError(
            "Atomic transaction required"
        )

    policy = conn.execute(
        "SELECT employee_auto_lunch_enabled "
        "FROM user WHERE id=?",
        (user_id,)
    ).fetchone()

    if policy is None or policy[0] not in (0, 1):
        raise AttendanceAdapterError(
            "Employee Auto Lunch setting unavailable"
        )

    auto_lunch_enabled = bool(policy[0])

    # WCCR_SUSPICIOUS_SHIFT_V1
    recent_end = conn.execute(
        """SELECT occurred_at
           FROM employee_time_events
           WHERE user_id=?
             AND event_type='END_SHIFT'
           ORDER BY id DESC LIMIT 1""",
        (user_id,)
    ).fetchone()
    rapid_restart = False
    if recent_end is not None:
        try:
            gap = (
                now - _parse_time(recent_end[0])
            ).total_seconds()
            rapid_restart = gap < 60
        except (ValueError, TypeError, OverflowError):
            rapid_restart = True
    restart_note = (
        "REVIEW: Rapid restart or invalid END_SHIFT timestamp"
        if rapid_restart else None
    )
    stamp = _sql_time(now)
    cursor = conn.execute(
        """INSERT INTO employee_time_shifts
           (user_id, started_at, ended_at, status,
            requires_review, auto_lunch_enabled, created_at)
           VALUES (?, ?, NULL, 'open', ?, ?, ?)""",
        (user_id, stamp, int(rapid_restart), int(auto_lunch_enabled), stamp)
    )
    shift_id = cursor.lastrowid
    conn.execute(
        """INSERT INTO employee_time_events
           (shift_id, user_id, event_type, occurred_at, note)
           VALUES (?, ?, 'LOGIN', ?, ?)""",
        (shift_id, user_id, stamp, restart_note)
    )
    return {
        "shift_id": shift_id,
        "action": "in",
        "existing_shift": False,
        "event_created": True
    }


def _active_pause(conn, shift_id):
    """Same event rules as EmployeeTimeTrackingService.get_active_pause."""
    rows = conn.execute(
        """SELECT event_type FROM employee_time_events
           WHERE shift_id=? ORDER BY id""",
        (shift_id,)
    ).fetchall()

    active = None
    for (event_type,) in rows:
        if event_type in ("LUNCH_START", "BREAK_START"):
            active = event_type.split("_")[0]
        elif event_type in ("LUNCH_END", "BREAK_END"):
            active = None
    return active


def clock_out(conn, *, user_id, expected_shift_id,
              verified_active_pause=None, verified_eligible,
              verified_authorized):
    if verified_eligible is not True or verified_authorized is not True:
        raise AttendanceAdapterError("Authorization required")
    if type(user_id) is not int or user_id < 1:
        raise AttendanceAdapterError("Invalid user")
    if type(expected_shift_id) is not int or expected_shift_id < 1:
        raise AttendanceAdapterError("Expected shift ID required")
    if verified_active_pause is not None:
        raise AttendanceAdapterError(
            "External pause state is not accepted"
        )
    if not conn.in_transaction:
        raise AttendanceAdapterError("Atomic transaction required")

    current = _open_shift(conn, user_id)
    if current is None or current[0] != expected_shift_id:
        raise AttendanceAdapterError("No matching open shift")

    pause = _active_pause(conn, expected_shift_id)
    now = _now()
    try:
        elapsed = (
            now - _parse_time(current[1])
        ).total_seconds()
        short_shift = elapsed < 60
    except (ValueError, TypeError, OverflowError):
        short_shift = True
    review = (
        bool(current[2])
        or pause is not None
        or short_shift
    )
    end_note = (
        "REVIEW: Short shift or invalid start timestamp"
        if short_shift else None
    )
    status = "pending_review" if review else "closed"
    stamp = _sql_time(now)

    updated = conn.execute(
        """UPDATE employee_time_shifts
           SET ended_at=?, status=?, requires_review=?
           WHERE id=? AND user_id=? AND ended_at IS NULL""",
        (stamp, status, int(review), expected_shift_id, user_id)
    )
    if updated.rowcount != 1:
        raise AttendanceAdapterError("Shift changed concurrently")

    if pause is not None:
        conn.execute(
            """INSERT INTO employee_time_events
               (shift_id,user_id,event_type,occurred_at,note)
               VALUES (?,?,'PAUSE_UNCLOSED',?,?)""",
            (expected_shift_id, user_id, stamp,
             "Unclosed " + pause + " at End Shift")
        )

    conn.execute(
        "INSERT INTO employee_time_events\n           (shift_id,user_id,event_type,occurred_at,note)\n           VALUES (?,?,'END_SHIFT',?,?)",
        (expected_shift_id, user_id, stamp, end_note)
    )

    return {
        "shift_id": expected_shift_id,
        "action": "out",
        "status": status,
        "requires_review": review,
        "active_pause": pause,
        "event_created": True
    }
