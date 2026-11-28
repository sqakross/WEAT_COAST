"""HTTP validation for administrative Auto Lunch estimates."""

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from services.attendance_retro_lunch_erp_v1 import (
    can_recalculate_lunch,
)

PACIFIC = ZoneInfo("America/Los_Angeles")

# Disabled until final integration verification.
HTTP_ENABLED = False


def local_today():
    return datetime.now(PACIFIC).date()


def can_access(actor):
    from services.attendance_permissions import (
        can_manage_attendance_users,
    )

    return (
        can_manage_attendance_users(actor)
        and can_recalculate_lunch(actor)
    )


def parse_date(value):
    if not isinstance(value, str):
        raise ValueError("Invalid date")

    parsed = date.fromisoformat(value)

    if parsed.isoformat() != value:
        raise ValueError("Invalid date")

    return parsed


def parse_period(first, last, *, today):
    first = parse_date(first)
    last = parse_date(last)

    if first > last:
        raise ValueError("Invalid date range")

    if last > today:
        raise ValueError("Future dates are not allowed")

    if (last - first).days > 92:
        raise ValueError("Select up to 93 days")

    skipped_today = last == today

    if skipped_today:
        last = today - timedelta(days=1)

    if first > last:
        return None, None, skipped_today

    return first, last, skipped_today


def historical_period_guard(conn, user_id, work_date):
    # Payroll Periods locking is intentionally deferred.
    # This guard does not assert that wages were unpaid.
    if not conn.in_transaction:
        return False

    if type(user_id) is not int or user_id <= 0:
        return False

    try:
        day = parse_date(work_date)
    except (TypeError, ValueError):
        return False

    return day < local_today()


def format_duration(seconds):
    if type(seconds) is not int or seconds < 0:
        raise ValueError("Invalid duration")

    minutes = seconds // 60

    return (
        str(minutes // 60).zfill(2)
        + ":"
        + str(minutes % 60).zfill(2)
    )


def format_result(result, skipped_today=False):
    message = (
        "Auto Lunch estimate: "
        + str(result["created"])
        + " day(s) updated; "
        + str(result["unchanged"])
        + " unchanged; "
        + str(result["skipped"])
        + " skipped. Added lunch: "
        + format_duration(result["lunch_seconds"])
        + "."
    )

    if skipped_today:
        message += " Today was excluded."

    return message
