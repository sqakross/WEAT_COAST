"""WCCR Terminal shift summary presentation core.

Read-only projection of existing Attendance Report V2 results.
No attendance mutations, policy changes or payroll approval.
"""

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

LA = ZoneInfo("America/Los_Angeles")
VERSION = 1


def _positive_id(value):
    if type(value) is not int or value <= 0:
        raise ValueError("Invalid identity")
    return value


def _utc(value):
    if isinstance(value, str):
        value = datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )

    if not isinstance(value, datetime):
        raise ValueError("Invalid timestamp")

    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)

    return value.astimezone(timezone.utc)


def _seconds(value):
    if type(value) is not int or value < 0:
        raise ValueError("Invalid duration")
    return value


def _time_text(value):
    return value.astimezone(LA).strftime(
        "%I:%M %p"
    ).lstrip("0")


def build_shift_summary(
    *,
    user_id,
    shift_id,
    started_at,
    ended_at,
    daily_reports,
):
    """Build a display-only summary from authoritative daily reports.

    Daily reports must be calculated by the existing ERP calculator.
    This module does not calculate or allocate Auto Lunch.
    """

    user_id = _positive_id(user_id)
    shift_id = _positive_id(shift_id)

    start = _utc(started_at)
    end = _utc(ended_at)

    if end <= start:
        raise ValueError("Invalid shift interval")

    result = {
        "version": VERSION,
        "user_id": user_id,
        "shift_id": shift_id,
        "clock_in": _time_text(start),
        "clock_out": _time_text(end),
        "started_at": start.isoformat(),
        "ended_at": end.isoformat(),
        "shift_elapsed_seconds": int(
            (end - start).total_seconds()
        ),
        "available": False,
        "scope": "workday",
        "status": "review_required",
        "worked_seconds": None,
        "lunch_seconds": None,
        "recorded_lunch_seconds": None,
        "auto_lunch_seconds": None,
        "break_seconds": None,
        "day_shift_seconds": None,
        "calculation_only": True,
        "payroll_approved": False,
    }

    if not isinstance(daily_reports, (list, tuple)):
        raise ValueError("Invalid daily reports")

    start_day = start.astimezone(LA).date()
    end_day = end.astimezone(LA).date()

    # A daily meal estimate must never be arbitrarily assigned
    # to one shift when a shift crosses calendar days.
    if start_day != end_day:
        result["status"] = "overnight_review"
        return result

    matches = []

    for row in daily_reports:
        if not isinstance(row, dict):
            raise ValueError("Invalid report row")

        if row.get("user_id") != user_id:
            raise ValueError("Employee scope mismatch")

        if row.get("date") == start_day.isoformat():
            matches.append(row)

    if len(matches) != 1:
        result["status"] = "summary_unavailable"
        return result

    daily = matches[0]

    if daily.get("payroll_approved") is not False:
        raise ValueError("Unexpected payroll approval")

    if daily.get("calculation_only") is not True:
        raise ValueError("Unexpected calculation scope")

    accepted = daily.get("accepted_shift_ids", [])
    excluded = daily.get("excluded_shift_ids", [])

    if shift_id not in accepted or shift_id in excluded:
        return result

    if (
        daily.get("available") is not True
        or daily.get("partial")
        or daily.get("open")
        or excluded
        or "review" in str(
            daily.get("status", "")
        ).lower()
    ):
        return result

    worked = _seconds(daily["worked_seconds"])
    lunch = _seconds(daily["lunch_seconds"])
    recorded_lunch = _seconds(
        daily["recorded_lunch_seconds"]
    )
    auto_lunch = _seconds(
        daily["auto_lunch_seconds"]
    )
    breaks = _seconds(daily["break_seconds"])
    gross = _seconds(daily["shift_seconds"])
    recorded_worked = _seconds(
        daily["recorded_worked_seconds"]
    )

    if lunch != recorded_lunch + auto_lunch:
        raise ValueError("Lunch reconciliation mismatch")

    if recorded_worked != worked + auto_lunch:
        raise ValueError("Worked reconciliation mismatch")

    if worked + lunch + breaks != gross:
        raise ValueError("Daily reconciliation mismatch")

    result.update({
        "available": True,
        "status": (
            "auto_lunch_estimate"
            if auto_lunch
            else "calculated"
        ),
        "worked_seconds": worked,
        "lunch_seconds": lunch,
        "recorded_lunch_seconds": recorded_lunch,
        "auto_lunch_seconds": auto_lunch,
        "break_seconds": breaks,
        "day_shift_seconds": gross,
    })

    return result